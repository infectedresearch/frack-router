from __future__ import annotations

import json
import zlib
from typing import Any

_MAGIC = b"frack-zlib-v1\0"


def encode_text(value: str | None) -> bytes | None:
    """Losslessly compress captured text with a self-identifying envelope."""
    if value is None:
        return None
    return _MAGIC + zlib.compress(value.encode("utf-8"), level=6)


def decode_text(value: str | bytes | None) -> str | None:
    """Decode compressed captures and legacy uncompressed SQLite TEXT values."""
    if value is None or isinstance(value, str):
        return value
    raw = bytes(value)
    if raw.startswith(_MAGIC):
        return zlib.decompress(raw[len(_MAGIC) :]).decode("utf-8")
    return raw.decode("utf-8")


def encode_json(value: Any) -> bytes | None:
    if value is None:
        return None
    return encode_text(json.dumps(value, ensure_ascii=False))


def decode_json(value: str | bytes | None) -> Any:
    text = decode_text(value)
    return json.loads(text) if text is not None else None
