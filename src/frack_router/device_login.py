from __future__ import annotations

import secrets
import time
from dataclasses import dataclass

_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
_TTL = 600.0
_INTERVAL = 3.0
_MAX_PENDING = 256
_START_LIMIT = 60
_IP_START_LIMIT = 10
_MAX_PENDING_PER_IP = 5
_START_WINDOW = 60.0


@dataclass
class _Grant:
    user_code: str
    device_code: str
    created: float
    interval: float
    client_ip: str = ""
    last_poll: float = 0.0
    key: str | None = None


class DeviceLogins:
    def __init__(self) -> None:
        self.now = time.time
        self._by_device: dict[str, _Grant] = {}
        self._by_user: dict[str, _Grant] = {}
        self._starts: list[float] = []
        self._starts_by_ip: dict[str, list[float]] = {}

    def start(self, verification_base: str, *, client_ip: str = "") -> dict | None:
        now = self.now()
        self._sweep(now)
        cutoff = now - _START_WINDOW
        self._starts = [stamp for stamp in self._starts if stamp > cutoff]
        if len(self._starts) >= _START_LIMIT or len(self._by_device) >= _MAX_PENDING:
            return None
        if client_ip:
            ip_starts = [s for s in self._starts_by_ip.get(client_ip, []) if s > cutoff]
            if ip_starts:
                self._starts_by_ip[client_ip] = ip_starts
            else:
                self._starts_by_ip.pop(client_ip, None)
            ip_pending = sum(1 for g in self._by_device.values() if g.client_ip == client_ip and g.key is None)
            if len(ip_starts) >= _IP_START_LIMIT or ip_pending >= _MAX_PENDING_PER_IP:
                return None
        user_code = self._user_code()
        device_code = secrets.token_urlsafe(32)
        grant = _Grant(
            user_code=user_code,
            device_code=device_code,
            created=now,
            interval=_INTERVAL,
            client_ip=client_ip,
        )
        self._by_device[device_code] = grant
        self._by_user[user_code] = grant
        self._starts.append(now)
        if client_ip:
            self._starts_by_ip.setdefault(client_ip, []).append(now)
        base = verification_base.rstrip("/")
        url = f"{base}?code={user_code}"
        return {
            "device_code": device_code,
            "user_code": user_code,
            "verification_uri": base,
            "verification_uri_complete": url,
            "expires_in": int(_TTL),
            "interval": int(_INTERVAL),
        }

    def poll(self, device_code: str) -> str:
        now = self.now()
        grant = self._by_device.get(device_code)
        if grant is None or now >= grant.created + _TTL:
            self._drop(grant)
            return "expired"
        if grant.key:
            key = grant.key
            self._drop(grant)
            return key
        if grant.last_poll and now - grant.last_poll < grant.interval:
            return "slow"
        grant.last_poll = now
        return "pending"

    def approve(self, user_code: str, key: str) -> str:
        now = self.now()
        grant = self._by_user.get(user_code.strip().upper())
        if grant is None or now >= grant.created + _TTL:
            self._drop(grant)
            return "expired"
        if grant.key:
            return "used"
        grant.key = key
        return "ok"

    def _user_code(self) -> str:
        for _ in range(8):
            raw = "".join(secrets.choice(_ALPHABET) for _ in range(8))
            code = f"{raw[:4]}-{raw[4:]}"
            if code not in self._by_user:
                return code
        raise RuntimeError("device code space exhausted")

    def _sweep(self, now: float) -> None:
        stale = [grant for grant in self._by_device.values() if now >= grant.created + _TTL]
        for grant in stale:
            self._drop(grant)

    def _drop(self, grant: _Grant | None) -> None:
        if grant is None:
            return
        self._by_device.pop(grant.device_code, None)
        current = self._by_user.get(grant.user_code)
        if current is grant:
            self._by_user.pop(grant.user_code, None)
