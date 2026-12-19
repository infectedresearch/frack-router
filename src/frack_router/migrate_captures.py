from __future__ import annotations

from typing import Any

import aiosqlite

from .capture_codec import decode_text, encode_text

_FIELDS = (
    "request_json",
    "response_json",
    "output_text",
    "thinking_text",
    "inbound_json",
    "upstream_json",
    "native_json",
)


async def migrate_legacy_captures(
    conn: aiosqlite.Connection,
    *,
    batch_size: int = 25,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Losslessly convert legacy capture TEXT values to compressed BLOBs."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    migrated = 0
    raw_bytes = 0
    stored_bytes = 0
    batches = 0
    where = " OR ".join(f"typeof({field})='text'" for field in _FIELDS)

    while max_batches is None or batches < max_batches:
        cursor = await conn.execute(
            f"SELECT id,{','.join(_FIELDS)} FROM rollouts WHERE {where} ORDER BY id LIMIT ?",  # noqa: S608
            (batch_size,),
        )
        rows = await cursor.fetchall()
        if not rows:
            break
        await conn.execute("BEGIN IMMEDIATE")
        try:
            for row in rows:
                values = []
                for field in _FIELDS:
                    value = row[field]
                    if value is None or isinstance(value, bytes):
                        values.append(value)
                        continue
                    blob = encode_text(value)
                    if decode_text(blob) != value:
                        raise ValueError(f"capture verification failed for rollout {row['id']} {field}")
                    raw_bytes += len(value.encode("utf-8"))
                    stored_bytes += len(blob or b"")
                    values.append(blob)
                await conn.execute(
                    f"UPDATE rollouts SET {','.join(f'{field}=?' for field in _FIELDS)} WHERE id=?",  # noqa: S608
                    (*values, row["id"]),
                )
                migrated += 1
            await conn.commit()
        except BaseException:
            if conn.in_transaction:
                await conn.rollback()
            raise
        batches += 1

    cursor = await conn.execute(f"SELECT COUNT(*) FROM rollouts WHERE {where}")  # noqa: S608
    remaining = int((await cursor.fetchone())[0])
    return {
        "migrated": migrated,
        "remaining": remaining,
        "batches": batches,
        "raw_bytes": raw_bytes,
        "stored_bytes": stored_bytes,
    }
