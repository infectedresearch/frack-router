"""Versions we advertise to upstreams, and the floor a rejection can raise.

Config sets the baseline. A provider that names a newer required version may
ratchet that baseline up, never down, so a pin is never silently undone.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_CLAUDE_GATE = re.compile(
    r"version\s+(\d+\.\d+\.\d+)\s+or\s+newer\s+is\s+required",
    re.I,
)
_GROK_GATE = re.compile(
    r"update\s+to\s+version\s+(\d+\.\d+\.\d+)\s+or\s+later",
    re.I,
)

DEFAULT_CLAUDE_VERSION = "2.1.283"
DEFAULT_GROK_VERSION = "1.0.40"
DEFAULT_OPENCODE_VERSION = "1.18.32"

_FLOOR_KEYS = {
    "claude": "client_identity.claude_version",
    "grok": "client_identity.grok_version",
}


def version_key(value: str) -> tuple[int, ...]:
    parts = []
    for piece in str(value).split("."):
        if not piece.isdigit():
            return ()
        parts.append(int(piece))
    return tuple(parts)


def version_lt(left: str, right: str) -> bool:
    a, b = version_key(left), version_key(right)
    if not a or not b:
        return False
    width = max(len(a), len(b))
    return a + (0,) * (width - len(a)) < b + (0,) * (width - len(b))


def claude_user_agent(version: str) -> str:
    return f"claude-cli/{version} (external, sdk-cli)"


def opencode_user_agent(version: str) -> str:
    return f"opencode/{version} ai-sdk/provider-utils/4.0.23 runtime/bun/1.3.14"


def parse_version_gate(status: int, text: str) -> tuple[str, str] | None:
    """(which, required_version) when a provider rejects us for being too old."""
    if status == 426 or "outdated" in text.lower() or "grok cli" in text.lower():
        match = _GROK_GATE.search(text)
        if match:
            return "grok", match.group(1)
    match = _CLAUDE_GATE.search(text)
    if match and status in (400, 403):
        return "claude", match.group(1)
    return None


@dataclass
class ClientIdentity:
    claude_version: str = DEFAULT_CLAUDE_VERSION
    grok_version: str = DEFAULT_GROK_VERSION
    opencode_version: str = DEFAULT_OPENCODE_VERSION
    _floors: dict[str, str] | None = None

    def __post_init__(self) -> None:
        if self._floors is None:
            self._floors = {
                "claude": self.claude_version,
                "grok": self.grok_version,
            }

    def current(self, which: str) -> str:
        if which == "claude":
            return self.claude_version
        if which == "grok":
            return self.grok_version
        return self.opencode_version

    def raise_to(self, which: str, required: str) -> bool:
        """Adopt required only when it is newer than both the live value and the config floor."""
        floor = (self._floors or {}).get(which, "0")
        if version_lt(required, floor) or not version_lt(self.current(which), required):
            return False
        if which == "claude":
            self.claude_version = required
        elif which == "grok":
            self.grok_version = required
        else:
            return False
        return True


async def load_learned_floors(conn, identity: ClientIdentity) -> None:
    for which, key in _FLOOR_KEYS.items():
        cursor = await conn.execute("SELECT value FROM router_settings WHERE key = ?", (key,))
        row = await cursor.fetchone()
        if row and row[0]:
            identity.raise_to(which, str(row[0]))
    await conn.commit()


async def persist_floor(conn, which: str, version: str) -> None:
    key = _FLOOR_KEYS.get(which)
    if not key:
        return
    await conn.execute(
        "INSERT INTO router_settings (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, version),
    )
    await conn.commit()
