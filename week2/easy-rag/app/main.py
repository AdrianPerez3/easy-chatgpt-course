import os
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Annotated
from uuid import UUID

import httpx
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from openai import OpenAI
from starlette.concurrency import run_in_threadpool

from app.assistants import AssistantStore
from app.provider import ChatProvider, ProviderError, event
from app.rag_manager import IngestionError, InvalidDocument, RAGManager
from app.schemas import MAX_DOCUMENT_BYTES, AssistantDefinition, ChatRequest, Settings


STATIC = Path(__file__).with_name("static")
SYSTEM_MESSAGE = "You are a helpful assistant. Use Markdown when it makes an answer easier to read."
REFUSAL = "I don't know. I couldn't find a relevant passage in the uploaded documents."
PAGE_POLICY = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)
SSE_HEADERS = {"Cache-Control": "no-cache"}


async def stream_refusal():
    yield event("context", {"request": None, "sources": []})
    yield event("delta", {"text": REFUSAL})
    yield event("done", {})


def create_app(
    settings: Settings | None = None,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    data_path: Path | str | None = None,
    embedding_function: Callable[[list[str]], list[list[float]]] | None = None,
) -> FastAPI:
    config = settings or Settings.load()
    if data_path is None:
        data_path = Path(os.environ.get("RAG_DATA_DIR", "data")) / "assistants.json"
    assistants = AssistantStore(Path(data_path))
    data_dir = assistants.path.parent
    app = FastAPI(title="EASY-RAG")

    def embed(texts: list[str]) -> list[list[float]]:
        with OpenAI(
            base_url=config.base_url, api_key=config.api_key or "ollama",
            max_retries=0, timeout=30.0,
        ) as client:
            response = client.embeddings.create(model="nomic-embed-text", input=texts)
        return [row.embedding for row in response.data]

    manager = partial(RAGManager, data_dir, embedding_function=embedding_function or embed)

    @app.exception_handler(RequestValidationError)
    async def invalid_message(_request: Request, error: RequestValidationError) -> JSONResponse:
        reason = error.errors()[0]["msg"].removeprefix("Value error, ")
        return JSONResponse({"detail": reason}, status_code=422)

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC / "index.html", headers={"Content-Security-Policy": PAGE_POLICY})

    @app.get("/api/assistants")
    def list_assistants():
        return {"assistants": [assistant.model_dump() for assistant in assistants.list()]}

    @app.post("/api/assistants", status_code=201)
    def create_assistant(definition: AssistantDefinition):
        return assistants.create(definition)

    @app.post("/api/assistants/{assistant_id}/documents", status_code=201)
    async def ingest_documents(
        assistant_id: UUID,
        files: Annotated[list[UploadFile], File(min_length=1, max_length=8)],
    ):
        assistant_key = str(assistant_id)
        if await run_in_threadpool(assistants.get, assistant_key) is None:
            raise HTTPException(status_code=404, detail="Assistant not found.")

        inputs = []
        for upload in files:
            content = await upload.read(MAX_DOCUMENT_BYTES + 1)
            if len(content) > MAX_DOCUMENT_BYTES:
                raise HTTPException(status_code=413, detail="Each document must be at most 2 MiB.")
            inputs.append((upload.filename or "", content))

        def ingest_batch():
            rag = manager(assistant_key)
            documents = [
                rag.ingest_document(filename, content, config.chunk_size, config.chunk_overlap)
                for filename, content in inputs
            ]
            return assistants.append_documents(assistant_key, documents)

        try:
            return await run_in_threadpool(ingest_batch)
        except InvalidDocument as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except (IngestionError, OSError) as error:
            raise HTTPException(
                status_code=503, detail="The documents could not be indexed. Check Ollama and try again."
            ) from error

    @app.get("/api/rag/config")
    def get_rag_config():
        return {
            "strategy": "character_window",
            "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap,
            "top_k": config.top_k,
            "threshold": config.threshold,
        }

    @app.get("/static/documents/{assistant_id}/{document_id}/{filename}", include_in_schema=False)
    def serve_document(assistant_id: UUID, document_id: UUID, filename: str):
        assistant = assistants.get(str(assistant_id))
        requested_url = f"/static/documents/{assistant_id}/{document_id}/{filename}"
        if assistant is not None:
            for document in assistant.documents:
                if document.id == str(document_id) and requested_url in {document.doc_url, document.md_url}:
                    file = data_dir / "documents" / str(assistant_id) / str(document_id) / filename
                    if file.is_file():
                        return FileResponse(
                            file,
                            media_type="application/pdf" if file.suffix == ".pdf" else "text/plain",
                            headers={"Content-Security-Policy": PAGE_POLICY, "X-Content-Type-Options": "nosniff"},
                        )
        raise HTTPException(status_code=404, detail="Document not found.")

    @app.post("/api/chat")
    async def chat(body: ChatRequest):
        system_prompt = SYSTEM_MESSAGE
        messages = [message.model_dump() for message in body.messages]
        sources = []
        if body.assistant_id is not None:
            assistant = await run_in_threadpool(assistants.get, body.assistant_id)
            if assistant is None:
                raise HTTPException(status_code=404, detail="Assistant not found.")
            question = messages[-1]["content"]
            if not isinstance(question, str):
                raise HTTPException(status_code=422, detail="Ask the document assistant a text question.")
            if assistant.documents:
                def retrieve():
                    return manager(assistant.id).query_rag(
                        question, assistant.documents, config.top_k, config.threshold
                    )

                try:
                    sources = await run_in_threadpool(retrieve)
                except Exception as error:
                    raise HTTPException(
                        status_code=503, detail="Document retrieval is unavailable. Check Ollama and try again."
                    ) from error
            if not sources:
                if body.stream:
                    return StreamingResponse(
                        stream_refusal(), media_type="text/event-stream", headers=SSE_HEADERS
                    )
                return {"answer": REFUSAL, "request": None, "usage": None, "sources": []}

            context = "\n\n---\n\n".join(
                f'[Source: {hit["title"]}, chunk {hit["chunk_number"]}, '
                f'cosine {hit["similarity"]:.4f}]\n{hit["chunk"]}'
                for hit in sources
            )
            system_prompt = assistant.system_prompt
            messages[-1]["content"] = assistant.fill_prompt(question, context)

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
        provenance = {"sources": sources} if body.assistant_id is not None else {}
        if body.stream:
            request["stream_options"] = {"include_usage": True}
            return StreamingResponse(
                provider.stream(request, **provenance),
                media_type="text/event-stream",
                headers=SSE_HEADERS,
            )
        try:
            answer = await provider.complete(request)
            return {**answer, **provenance}
        except ProviderError as error:
            error_body = {"detail": str(error)}
            if error.received_response:
                error_body["request"] = request
            return JSONResponse(error_body, status_code=502)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


app = create_app()
