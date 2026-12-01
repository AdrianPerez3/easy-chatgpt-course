from __future__ import annotations


import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from uuid import uuid4

from pydantic import TypeAdapter

from app.schemas import Assistant, AssistantDefinition, AssistantDocument


RECORDS = TypeAdapter(dict[str, Assistant])
WRITE_LOCK = Lock()


class AssistantStore:
    def __init__(self, path: Path):
        self.path = path

    def _read(self) -> dict[str, Assistant]:
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            return {}
        return RECORDS.validate_json(raw)

    def _write(self, records: dict[str, Assistant]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = NamedTemporaryFile(dir=self.path.parent, delete=False)
        temporary_path = Path(temporary.name)
        try:
            with temporary:
                temporary.write(RECORDS.dump_json(records, indent=2))
                temporary.flush()
                os.fsync(temporary.fileno())
                temporary_path.replace(self.path)
        finally:
            temporary_path.unlink(missing_ok=True)

    def list(self) -> list[Assistant]:
        return list(self._read().values())

    def get(self, assistant_id: str) -> Assistant | None:
        return self._read().get(assistant_id)

    def create(self, definition: AssistantDefinition) -> Assistant:
        assistant = Assistant(id=str(uuid4()), **definition.model_dump())
        with WRITE_LOCK:
            records = self._read()
            records[assistant.id] = assistant
            self._write(records)
        return assistant

    def append_documents(
        self, assistant_id: str, documents: list[AssistantDocument]
    ) -> Assistant:
        with WRITE_LOCK:
            records = self._read()
            assistant = records[assistant_id]
            assistant.documents.extend(documents)
            self._write(records)
        return assistant
