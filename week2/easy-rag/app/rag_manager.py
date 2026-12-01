"""Convert, store, index and retrieve an assistant's published documents."""

from collections.abc import Callable
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from collections_manager import Collection, create_collection, insert, query
from markitdown import MarkItDown, StreamInfo
from markitdown.converters import PdfConverter

from app.schemas import AssistantDocument


MEDIA_TYPES = {
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".pdf": "application/pdf",
}


class InvalidDocument(ValueError):
    """The upload cannot be converted into usable document text."""


class IngestionError(RuntimeError):
    """The upload could not be stored or embedded."""


def convert_document(filename: str, content: bytes) -> tuple[str, str, str]:
    if not filename or len(filename) > 255 or any(char in filename for char in "/\\\x00"):
        raise InvalidDocument("Choose a valid filename.")
    suffix = Path(filename).suffix.lower()
    if suffix not in MEDIA_TYPES or not Path(filename).stem.strip():
        raise InvalidDocument("Choose a .txt, .md, or .pdf document.")
    if suffix == ".pdf":
        if b"%PDF-" not in content[:1024]:
            raise InvalidDocument("The uploaded file is not a valid PDF.")
    else:
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise InvalidDocument("Choose a UTF-8 text or Markdown file.") from error
        if not text.strip() or "\x00" in text:
            raise InvalidDocument("Choose a non-empty text or Markdown file.")

    try:
        stream_info = StreamInfo(extension=suffix, mimetype=MEDIA_TYPES[suffix])
        stream = BytesIO(content)
        if suffix == ".pdf":
            result = PdfConverter().convert(stream, stream_info)
        else:
            result = MarkItDown().convert_stream(stream, stream_info=stream_info)
    except Exception as error:
        raise InvalidDocument("Could not convert the document to Markdown.") from error

    markdown = result.text_content.strip()
    if not markdown:
        raise InvalidDocument("The document has no extractable text.")
    title = (result.title or "").strip() or Path(filename).stem
    return title, markdown, suffix


def chunk_by_chars(markdown: str, size: int, overlap: int) -> list[str]:
    chunks = []
    for start in range(0, len(markdown), size - overlap):
        end = start + size
        chunk = markdown[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(markdown):
            break
    return chunks


class RAGManager:
    def __init__(
        self,
        data_dir: Path,
        assistant_id: str,
        embedding_function: Callable[[list[str]], list[list[float]]],
    ):
        self.data_dir = data_dir
        self.assistant_id = assistant_id
        self.embedding_function = embedding_function

    def _collection(self) -> Collection:
        return create_collection(
            f"assistant-{self.assistant_id}",
            embedding_function=self.embedding_function,
            metric="cosine",
            persist_path=str(self.data_dir / "collections"),
        )

    def ingest_document(
        self, filename: str, content: bytes, chunk_size: int, chunk_overlap: int
    ) -> AssistantDocument:
        title, markdown, suffix = convert_document(filename, content)
        chunks = chunk_by_chars(markdown, chunk_size, chunk_overlap)
        document_id = str(uuid4())
        directory = self.data_dir / "documents" / self.assistant_id / document_id
        original = directory / f"original{suffix}"
        converted = directory / "converted.md"
        prefix = f"/static/documents/{self.assistant_id}/{document_id}"
        document = AssistantDocument(
            id=document_id,
            filename=filename,
            title=title,
            doc_url=f"{prefix}/{original.name}",
            md_url=f"{prefix}/{converted.name}",
            chunk_count=len(chunks),
            chunking_strategy=f"chars(size={chunk_size},overlap={chunk_overlap})",
            ingested_at=datetime.now(timezone.utc).date().isoformat(),
        )
        metadata = {
            "source": document.id,
            "doc_url": document.doc_url,
            "md_url": document.md_url,
            "title": document.title,
            "chunking_strategy": document.chunking_strategy,
            "ingested_at": document.ingested_at,
        }
        created = False
        try:
            directory.mkdir(parents=True, exist_ok=False)
            created = True
            original.write_bytes(content)
            converted.write_text(markdown + "\n", encoding="utf-8")
            collection = self._collection()
            for number, chunk in enumerate(chunks):
                result = insert(collection, chunk, {**metadata, "chunk_number": number})
                if not result["ok"]:
                    raise RuntimeError(result["error"])
        except Exception as error:
            try:
                if created:
                    original.unlink(missing_ok=True)
                    converted.unlink(missing_ok=True)
                    directory.rmdir()
            except OSError:
                # The manifest excludes unpublished documents even if cleanup fails.
                pass
            raise IngestionError("Could not store or index the document. Please try again.") from error
        return document

    def query_rag(
        self, question: str, documents: list[AssistantDocument], top_k: int, threshold: float
    ) -> list[dict]:
        if not documents:
            return []

        collection = self._collection()
        documents_by_id = {document.id: document for document in documents}
        published_count = sum(document.chunk_count for document in documents_by_id.values())
        unpublished_count = max(0, collection.count() - published_count)
        # Unpublished chunks can remain after a failed insert or manifest write.
        # Retrieve enough candidates to leave room for top_k published matches.
        hits = query(collection, question, top_k=top_k + unpublished_count, threshold=threshold)
        return [
            {**hit["metadata"], "chunk": hit["chunk"], "similarity": hit["similarity"]}
            for hit in hits
            if hit["metadata"]["source"] in documents_by_id
        ][:top_k]
