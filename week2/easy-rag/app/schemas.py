import base64
import binascii
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


MAX_IMAGE_BYTES = 4 * 1024 * 1024
MAX_DOCUMENT_BYTES = 2 * 1024 * 1024
MAX_PROMPT_CHARS = 12000
IMAGE_PREFIXES = {
    "data:image/png;base64": b"\x89PNG\r\n\x1a\n",
    "data:image/jpeg;base64": b"\xff\xd8\xff",
    "data:image/webp;base64": b"RIFF",
}
Prompt = Annotated[str, Field(min_length=1, max_length=MAX_PROMPT_CHARS)]
TEMPLATE_FIELDS = re.compile(r"\{(?:context|user_input)\}")


@dataclass(frozen=True)
class Settings:
    """RAG configuration settings."""
    base_url: str
    api_key: str
    model: str
    chunk_size: int = 800
    chunk_overlap: int = 100
    top_k: int = 3
    threshold: float = 0.4912

    def __post_init__(self):
        if not 100 <= self.chunk_size <= 2000:
            raise ValueError("RAG_CHUNK_SIZE must be between 100 and 2000.")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("RAG_CHUNK_OVERLAP must be smaller than RAG_CHUNK_SIZE.")
        if not 1 <= self.top_k <= 12:
            raise ValueError("RAG_TOP_K must be between 1 and 12.")
        if not -1 <= self.threshold <= 1:
            raise ValueError("RAG_THRESHOLD must be a cosine similarity from -1 to 1.")

    @classmethod
    def load(cls) -> "Settings":
        """Load settings from environment and .env file."""
        from dotenv import dotenv_values

        config = dotenv_values(
            Path(__file__).resolve().parents[1] / ".env"
        )

        def get(name: str, default: str = "") -> str:
            return (os.environ.get(name, config.get(name)) or default).strip()

        chunk_size = int(get("RAG_CHUNK_SIZE", "800"))
        chunk_overlap = int(get("RAG_CHUNK_OVERLAP", "100"))
        top_k = int(get("RAG_TOP_K", "3"))
        threshold = float(get("RAG_THRESHOLD", "0.4912"))

        return cls(
            base_url=get("OPENAI_ENDPOINT", "http://127.0.0.1:11434/v1"),
            api_key=get("OPENAI_API_KEY", "ollama"),
            model=get("MODEL", "qwen3:1.7b"),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            top_k=top_k,
            threshold=threshold,
        )

    def chat_endpoint(self) -> str:
        """Build the chat endpoint URL."""
        from urllib.parse import urlsplit

        try:
            url = urlsplit(self.base_url)
            port = url.port
        except ValueError as error:
            raise ValueError(
                "Set OPENAI_ENDPOINT to a valid HTTP API base URL."
            ) from error
        if url.scheme not in {"http", "https"} or not url.hostname:
            raise ValueError("Set OPENAI_ENDPOINT to the provider's HTTP API base URL.")
        if port == 0:
            raise ValueError("Set a valid port in OPENAI_ENDPOINT.")
        if url.username or url.password or url.query or url.fragment:
            raise ValueError("Use a plain provider base URL in OPENAI_ENDPOINT.")
        if not self.model:
            raise ValueError("Set MODEL to the provider's model ID.")
        return f"{self.base_url.rstrip('/')}/chat/completions"


class AssistantDefinition(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    system_prompt: Prompt
    prompt_template: Prompt

    @field_validator("name", "system_prompt")
    @classmethod
    def check_nonempty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Enter an assistant name and system prompt.")
        return value

    @field_validator("prompt_template")
    @classmethod
    def check_template(cls, value: str) -> str:
        if set(TEMPLATE_FIELDS.findall(value)) != {"{context}", "{user_input}"}:
            raise ValueError("Include {context} and {user_input} in the prompt template.")
        return value


class AssistantDocument(BaseModel):
    id: str
    filename: str
    title: str
    doc_url: str
    md_url: str
    chunk_count: int
    chunking_strategy: str
    ingested_at: str


class Assistant(AssistantDefinition):
    id: str
    documents: list[AssistantDocument] = Field(default_factory=list)

    def fill_prompt(self, question: str, context: str) -> str:
        values = {"{context}": context, "{user_input}": question}
        return TEMPLATE_FIELDS.sub(lambda match: values[match.group()], self.prompt_template)


class ImageUrl(BaseModel):
    url: str

    @field_validator("url")
    @classmethod
    def check_image(cls, value: str) -> str:
        header, separator, encoded = value.partition(",")
        if not separator or header not in IMAGE_PREFIXES:
            raise ValueError("Attach a PNG, JPEG, or WebP image.")
        if len(encoded) > 4 * ((MAX_IMAGE_BYTES + 2) // 3):
            raise ValueError("Each image must be 4 MiB or smaller.")
        try:
            image = base64.b64decode(encoded, validate=True)
        except binascii.Error as error:
            raise ValueError("The attachment is not valid base64 data.") from error
        if len(image) > MAX_IMAGE_BYTES:
            raise ValueError("Each image must be 4 MiB or smaller.")
        if not image.startswith(IMAGE_PREFIXES[header]):
            raise ValueError("The attachment does not match its declared image type.")
        if header == "data:image/webp;base64" and image[8:12] != b"WEBP":
            raise ValueError("The attachment does not match its declared image type.")
        return value


class TextPart(BaseModel):
    type: Literal["text"]
    text: Prompt


class ImagePart(BaseModel):
    type: Literal["image_url"]
    image_url: ImageUrl


ContentPart = Annotated[TextPart | ImagePart, Field(discriminator="type")]


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str | Annotated[list[ContentPart], Field(min_length=2, max_length=2)]

    @model_validator(mode="after")
    def check_content(self):
        if isinstance(self.content, str):
            if not self.content.strip():
                raise ValueError("Write a message before sending it.")
            if self.role == "user" and len(self.content) > MAX_PROMPT_CHARS:
                raise ValueError(
                    f"User messages must be {MAX_PROMPT_CHARS} characters or fewer."
                )
            return self
        if self.role != "user":
            raise ValueError("Only user messages can carry an image.")
        question, attachment = self.content
        if not isinstance(question, TextPart) or not question.text.strip():
            raise ValueError("Write a question for the attached image.")
        if not isinstance(attachment, ImagePart):
            raise ValueError("Attach one image with your question.")
        return self


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=61)
    stream: bool = False
    assistant_id: str | None = None

    @model_validator(mode="after")
    def check_history(self):
        for index, message in enumerate(self.messages):
            expected_role = "user" if index % 2 == 0 else "assistant"
            if message.role != expected_role:
                raise ValueError(
                    "Conversation must alternate between user and assistant."
                )
        if self.messages[-1].role != "user":
            raise ValueError("The last turn must be a user message.")
        return self
