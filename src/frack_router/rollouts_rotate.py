"""Seal the live concatenated-gzip rollouts capture without losing bytes.

PersistenceWriter records absolute byte offsets in persistence_outbox and
rewrites via seek/truncate/fsync. Renaming or truncating the live file while
any outbox row still holds an offset against the old size is unsafe. This
module therefore requires the writer to be stopped and the outbox drained
before the cut.

The cut itself is an atomic rename of the live file into a dated sealed
directory, followed by creating a fresh empty live file. Upload to Ceph is
intentionally left to an external orchestrator so the sandboxed frack unit
never needs object-storage credentials.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_SIZE_THRESHOLD_BYTES = 8 * 1024 * 1024 * 1024
DEFAULT_MAX_AGE_SECONDS = 14 * 86400


@dataclass(frozen=True, slots=True)
class RotateResult:
    sealed_dir: Path
    sealed_path: Path
    manifest_path: Path
    complete_path: Path
    source_bytes: int
    source_sha256: str
    members: int
    skipped: bool
    reason: str


def live_jsonl_path(data_dir: Path) -> Path:
    return data_dir / "rollouts.jsonl.gz"


def sealed_root(data_dir: Path) -> Path:
    return data_dir / "sealed-rollouts"


def access_log_path(data_dir: Path) -> Path:
    return data_dir / "access.jsonl"


def rotate_access_log(
    data_dir: Path,
    *,
    db_path: Path | None = None,
    min_bytes: int = 64 * 1024 * 1024,
    now: float | None = None,
) -> Path | None:
    """Rename a drained access log. Caller must have stopped the writer."""
    path = access_log_path(data_dir)
    if not path.exists() or path.stat().st_size < min_bytes:
        return None
    if pending_outbox_count(db_path or data_dir / "frack.db"):
        raise RuntimeError("refusing to rotate access.jsonl while outbox offsets are live")
    stamp = datetime.fromtimestamp(now or time.time(), timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = data_dir / f"access-{stamp}.jsonl"
    os.replace(path, dest)
    path.touch(mode=0o660)
    return dest


def pending_outbox_count(db_path: Path) -> int:
    raw = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        row = raw.execute(
            "SELECT COUNT(*) FROM persistence_outbox "
            "WHERE archive_done=0 OR access_done=0"
        ).fetchone()
        return int(row[0] if row else 0)
    finally:
        raw.close()


def _sha256_file(path: Path, *, chunk: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def verify_concatenated_gzip(path: Path, *, chunk: int = 8 * 1024 * 1024) -> int:
    """Return member count; raise if any member is corrupt or truncated.

    ``gzip.GzipFile`` transparently concatenates members, so counting uses
    ``zlib.decompressobj(wbits=31)`` and walks ``unused_data`` while streaming.
    """
    import zlib

    size = path.stat().st_size
    if size == 0:
        return 0
    members = 0
    decoder = zlib.decompressobj(wbits=31)
    member_start = 0
    consumed = 0
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            cursor = 0
            while cursor < len(block):
                try:
                    decoder.decompress(block[cursor:])
                except zlib.error as exc:
                    raise RuntimeError(
                        f"corrupt gzip member at offset {member_start} in {path}: {exc}"
                    ) from exc
                if decoder.unused_data:
                    unused = len(decoder.unused_data)
                    used = len(block) - cursor - unused
                    consumed += used
                    members += 1
                    member_start = consumed
                    cursor = len(block) - unused
                    decoder = zlib.decompressobj(wbits=31)
                    continue
                consumed += len(block) - cursor
                cursor = len(block)
        try:
            decoder.flush()
        except zlib.error as exc:
            raise RuntimeError(
                f"corrupt gzip member at offset {member_start} in {path}: {exc}"
            ) from exc
        if not decoder.eof:
            raise RuntimeError(
                f"truncated gzip member at offset {member_start} in {path}"
            )
        members += 1
    if members == 0:
        raise RuntimeError(f"no gzip members found in non-empty {path}")
    return members


def newest_sealed_complete_mtime(data_dir: Path) -> float | None:
    root = sealed_root(data_dir)
    if not root.is_dir():
        return None
    newest: float | None = None
    for child in root.iterdir():
        complete = child / "COMPLETE"
        if child.is_dir() and complete.is_file():
            mtime = complete.stat().st_mtime
            newest = mtime if newest is None else max(newest, mtime)
    return newest


def should_rotate(
    data_dir: Path,
    *,
    size_threshold_bytes: int = DEFAULT_SIZE_THRESHOLD_BYTES,
    max_age_seconds: int = DEFAULT_MAX_AGE_SECONDS,
    now: float | None = None,
    force: bool = False,
) -> tuple[bool, str]:
    if force:
        return True, "forced"
    path = live_jsonl_path(data_dir)
    if not path.exists():
        return False, "live rollouts.jsonl.gz missing"
    size = path.stat().st_size
    if size <= 0:
        return False, "live rollouts.jsonl.gz empty"
    if size >= size_threshold_bytes:
        return True, f"size {size} >= threshold {size_threshold_bytes}"
    clock = time.time() if now is None else now
    last = newest_sealed_complete_mtime(data_dir)
    age_base = last if last is not None else path.stat().st_mtime
    age = max(0.0, clock - age_base)
    if age >= max_age_seconds:
        return True, f"age {int(age)}s >= max_age {max_age_seconds}s"
    return False, (
        f"below thresholds (size={size}, age_s={int(age)}, "
        f"threshold={size_threshold_bytes}, max_age={max_age_seconds})"
    )


def _stamp(when: float | None = None) -> str:
    return datetime.fromtimestamp(
        time.time() if when is None else when, timezone.utc
    ).strftime("%Y-%m-%d")


def cut_live_rollouts(
    data_dir: Path,
    *,
    db_path: Path | None = None,
    stamp: str | None = None,
    writer_pids: tuple[int, ...] = (),
) -> RotateResult:
    """Atomically rename the live capture aside and create a fresh empty file.

    Does **not** hash/verify or write COMPLETE — those belong in
    ``finalize_sealed_rollouts`` after the writer has been restarted, so a
    multi-GB seal does not extend proxy downtime.
    """
    data_dir = data_dir.resolve()
    live = live_jsonl_path(data_dir)
    db = (db_path or (data_dir / "frack.db")).resolve()
    if writer_pids:
        raise RuntimeError(
            f"refusing rotate while writer pids still running: {writer_pids}"
        )
    if not live.exists():
        raise FileNotFoundError(f"missing live capture: {live}")
    size = live.stat().st_size
    if size <= 0:
        raise RuntimeError(f"refusing to seal empty capture: {live}")
    pending = pending_outbox_count(db)
    if pending:
        raise RuntimeError(
            f"refusing rotate with {pending} pending persistence_outbox rows"
        )

    day = stamp or _stamp()
    dest_dir = sealed_root(data_dir) / day
    if dest_dir.exists():
        day = f"{day}T{datetime.now(timezone.utc).strftime('%H%M%SZ')}"
        dest_dir = sealed_root(data_dir) / day
    dest_dir.mkdir(parents=True, exist_ok=False)
    try:
        os.chmod(sealed_root(data_dir), 0o2770)
        os.chmod(dest_dir, 0o2770)
    except OSError:
        pass

    sealed = dest_dir / "rollouts.jsonl.gz"
    os.rename(live, sealed)
    try:
        os.chmod(sealed, 0o440)
    except OSError:
        pass

    live.touch(exist_ok=False)
    try:
        stat = sealed.stat()
        os.chown(live, stat.st_uid, stat.st_gid)
    except OSError:
        pass
    try:
        os.chmod(live, 0o660)
    except OSError:
        pass

    # Marker so a crash between cut and finalize is visible.
    pending_path = dest_dir / "CUT_PENDING"
    pending_path.write_text(
        f"cut {day} bytes={size} awaiting finalize\n", encoding="utf-8"
    )

    return RotateResult(
        sealed_dir=dest_dir,
        sealed_path=sealed,
        manifest_path=dest_dir / "MANIFEST.json",
        complete_path=dest_dir / "COMPLETE",
        source_bytes=size,
        source_sha256="",
        members=0,
        skipped=False,
        reason="cut",
    )


def finalize_sealed_rollouts(sealed_dir: Path) -> RotateResult:
    """Verify gzip integrity + sha256, then write MANIFEST and COMPLETE."""
    sealed_dir = sealed_dir.resolve()
    sealed = sealed_dir / "rollouts.jsonl.gz"
    if not sealed.is_file():
        raise FileNotFoundError(f"missing sealed capture: {sealed}")
    size = sealed.stat().st_size
    members = verify_concatenated_gzip(sealed)
    digest = _sha256_file(sealed)
    stamp = sealed_dir.name
    manifest = {
        "source": "rollouts.jsonl.gz",
        "sealed_at": datetime.now(timezone.utc).isoformat(),
        "stamp": stamp,
        "source_bytes": size,
        "source_sha256": digest,
        "archive": sealed.name,
        "archive_bytes": size,
        "archive_sha256": digest,
        "compression": "concatenated-gzip-members",
        "members": members,
        "verified": "gzip member integrity, sha256",
    }
    manifest_path = sealed_dir / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    try:
        os.chmod(manifest_path, 0o440)
    except OSError:
        pass
    text_manifest = sealed_dir / "MANIFEST.txt"
    text_manifest.write_text(
        "\n".join(
            [
                f"source: {manifest['source']}",
                f"source_bytes: {manifest['source_bytes']}",
                f"source_sha256: {manifest['source_sha256']}",
                f"archive: {manifest['archive']}",
                f"archive_bytes: {manifest['archive_bytes']}",
                f"archive_sha256: {manifest['archive_sha256']}",
                f"compression: {manifest['compression']}",
                f"members: {manifest['members']}",
                f"verified: {manifest['verified']}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    try:
        os.chmod(text_manifest, 0o440)
    except OSError:
        pass
    complete_path = sealed_dir / "COMPLETE"
    complete_path.write_text(
        f"sealed {stamp} bytes={size} sha256={digest} members={members}\n",
        encoding="utf-8",
    )
    try:
        os.chmod(complete_path, 0o440)
    except OSError:
        pass
    pending_path = sealed_dir / "CUT_PENDING"
    if pending_path.exists():
        pending_path.unlink()
    return RotateResult(
        sealed_dir=sealed_dir,
        sealed_path=sealed,
        manifest_path=manifest_path,
        complete_path=complete_path,
        source_bytes=size,
        source_sha256=digest,
        members=members,
        skipped=False,
        reason="finalized",
    )


def rotate_live_rollouts(
    data_dir: Path,
    *,
    db_path: Path | None = None,
    stamp: str | None = None,
    require_service_stopped: bool = True,
    writer_pids: tuple[int, ...] = (),
    finalize: bool = True,
) -> RotateResult:
    """Cut the live capture; optionally finalize (verify+COMPLETE) in-process.

    Production orchestration should call ``cut_live_rollouts``, restart the
    writer, then ``finalize_sealed_rollouts`` so hashing happens online.
    """
    del require_service_stopped  # enforced by caller / CLI service check
    cut = cut_live_rollouts(
        data_dir, db_path=db_path, stamp=stamp, writer_pids=writer_pids
    )
    if not finalize:
        return cut
    return finalize_sealed_rollouts(cut.sealed_dir)


def cold_monthly_archives(
    data_dir: Path,
    *,
    keep_days: int = 7,
    now: float | None = None,
) -> list[Path]:
    """Monthly SQLite archives whose calendar month is fully past the hot window."""
    clock = time.time() if now is None else now
    archive_dir = data_dir / "archive"
    if not archive_dir.is_dir():
        return []
    # A month YYYY-MM is cold once (end of month + keep_days) has passed.
    cold: list[Path] = []
    for path in sorted(archive_dir.glob("rollouts-????-??.db")):
        stamp = path.stem.removeprefix("rollouts-")
        try:
            year_s, month_s = stamp.split("-", 1)
            year, month = int(year_s), int(month_s)
        except ValueError:
            continue
        if month == 12:
            next_month = datetime(year + 1, 1, 1, tzinfo=timezone.utc)
        else:
            next_month = datetime(year, month + 1, 1, tzinfo=timezone.utc)
        cold_after = next_month.timestamp() + keep_days * 86400
        if clock >= cold_after:
            cold.append(path)
    return cold
