import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from dotenv import dotenv_values
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from app.assistants import AssistantStore
from app.provider import ChatProvider, ProviderError
from app.schemas import (
    MAX_DOCUMENT_BYTES,
    AssistantDefinition,
    AssistantDocument,
    ChatRequest,
)


STATIC = Path(__file__).with_name("static")
SYSTEM_MESSAGE = (
    "You are a helpful assistant. Use Markdown when it makes an answer easier to read."
)
PAGE_POLICY = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)


@dataclass(frozen=True)
class Settings:
    base_url: str
    api_key: str
    model: str

    @classmethod
    def load(cls) -> "Settings":
        config = dotenv_values(Path(__file__).resolve().parents[1] / ".env")

        def get(name: str) -> str:
            return (os.environ.get(name, config.get(name)) or "").strip()

        return cls(get("OPENAI_ENDPOINT"), get("OPENAI_API_KEY"), get("MODEL"))

    def chat_endpoint(self) -> str:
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


def create_app(
    settings: Settings | None = None,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    data_path: Path | str | None = None,
) -> FastAPI:
    config = settings if settings is not None else Settings.load()
    if data_path is None:
        data_path = os.environ.get("ASSISTANTS_FILE") or "data/assistants.json"
    assistants = AssistantStore(Path(data_path))
    app = FastAPI(title="EASY-ASSISTANT")
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.exception_handler(RequestValidationError)
    async def invalid_message(
        _request: Request, error: RequestValidationError
    ) -> JSONResponse:
        reason = error.errors()[0]["msg"].removeprefix("Value error, ")
        return JSONResponse({"detail": reason}, status_code=422)

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(
            STATIC / "index.html", headers={"Content-Security-Policy": PAGE_POLICY}
        )

    @app.get("/api/assistants")
    def list_assistants():
        return {"assistants": [assistant.summary() for assistant in assistants.list()]}

    @app.post("/api/assistants", status_code=201)
    def create_assistant(definition: AssistantDefinition):
        return assistants.create(definition).summary()

    @app.put("/api/assistants/{assistant_id}/document")
    async def attach_document(
        assistant_id: str,
        request: Request,
        filename: str = Query(min_length=1, max_length=255),
    ):
        if not filename.strip() or any(char in filename for char in ("/", "\\", "\x00")):
            raise HTTPException(status_code=422, detail="Choose a valid filename.")
        content = bytearray()
        async for chunk in request.stream():
            if len(content) + len(chunk) > MAX_DOCUMENT_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"The document must be {MAX_DOCUMENT_BYTES // 1024} KiB or smaller.",
                )
            content.extend(chunk)
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError as error:
            raise HTTPException(status_code=422, detail="Choose a UTF-8 text file.") from error
        if not text.removeprefix("\ufeff").strip() or "\x00" in text:
            raise HTTPException(
                status_code=422, detail="Choose a non-empty plain-text document."
            )
        document = AssistantDocument(filename=filename, text=text)
        assistant = await run_in_threadpool(assistants.attach, assistant_id, document)
        if assistant is None:
            raise HTTPException(status_code=404, detail="Assistant not found.")
        return assistant.summary()

    @app.post("/api/chat")
    async def chat(body: ChatRequest):
        system_prompt = SYSTEM_MESSAGE
        messages = [message.model_dump() for message in body.messages]
        if body.assistant_id is not None:
            assistant = await run_in_threadpool(assistants.get, body.assistant_id)
            if assistant is None:
                raise HTTPException(status_code=404, detail="Assistant not found.")
            if assistant.document is None:
                raise HTTPException(status_code=409, detail="Attach a document before chatting.")
            system_prompt = assistant.system_prompt
            last_message = messages[-1]
            content = last_message["content"]
            if isinstance(content, str):
                last_message["content"] = assistant.fill_prompt(
                    content, assistant.document.text
                )
            else:
                text_part = content[0]
                text_part["text"] = assistant.fill_prompt(
                    text_part["text"], assistant.document.text
                )
        try:
            endpoint = config.chat_endpoint()
        except ValueError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

        request = {
            "model": config.model,
            "messages": [{"role": "system", "content": system_prompt}, *messages],
            "stream": body.stream,
        }
        provider = ChatProvider(endpoint, config.api_key, transport)
        if body.stream:
            request["stream_options"] = {"include_usage": True}
            return StreamingResponse(
                provider.stream(request),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache"},
            )
        try:
            return await provider.complete(request)
        except ProviderError as error:
            error_body = {"detail": str(error)}
            if error.received_response:
                error_body["request"] = request
            return JSONResponse(error_body, status_code=502)

    return app


app = create_app()
