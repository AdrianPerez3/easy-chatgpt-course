"""Read the specific model used for the CPU experiment. No downloads or changes."""

from pathlib import Path
import hashlib
import struct

DIGEST = "bfb40fc6bb9c3b2ed529b480e04f824c005ea8f86733d4ebbf0c204de484891e"
p = Path.home() / ".ollama" / "models" / "blobs" / ("sha256-" + DIGEST)


def inspect_gguf(f):
    def get(fmt):
        return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

    def string():
        return f.read(get("Q")).decode()

    def read(t):
        if t == 8:
            return string()
        if t == 9:
            subtype = get("I")
            return [read(subtype) for _ in range(get("Q"))]
        return get("BbHhIif?..Qqd"[t])

    if f.read(4) != b"GGUF" or get("I") != 3:
        raise ValueError("Expected GGUF v3")
    n = get("Q")
    data = {string(): read(get("I")) for _ in range(get("Q"))}
    tensors = {}
    for _ in range(n):
        k = string()
        shape = [get("Q") for _ in range(get("I"))]
        kind = get("I")
        offset = get("Q")
        tensors[k] = (list(reversed(shape)), kind, offset)
    return data, tensors, (f.tell() + 31) // 32 * 32


with p.open("rb") as stream:
    if hashlib.file_digest(stream, "sha256").hexdigest() != DIGEST:
        raise ValueError("Only the measured Ministral 3 14B build is supported")
    stream.seek(0)
    data, tensors, base = inspect_gguf(stream)
