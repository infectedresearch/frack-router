from __future__ import annotations

import ipaddress
import logging
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

log = logging.getLogger("frack_router.config")

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    backend: str
    upstream_id: str
    context: int = 128000
    output: int = 16384
    # Server-side upstream body additions (never client-controlled), e.g.
    # {"chat_template_kwargs": {"enable_thinking": false}} for lab vLLM.
    extra: tuple[tuple[str, Any], ...] = ()
    reasoning: bool = False
    # OpenCode AI SDK model options keyed by the names shown by /variant.
    variants: tuple[tuple[str, dict[str, Any]], ...] = ()
    # List-price input $/MTok from the catalog. None means unknown, never free.
    input_rate: float | None = None
    admin_only: bool = False
    manual_owner: int | None = None


@dataclass(frozen=True)
class BackendSpec:
    name: str
    type: str
    base_url: str
    api_key_env: str
    # Wire "flavor": how a real OpenCode client would talk to this upstream.
    #   openai_compat  -> @ai-sdk/openai-compatible (stream_options, string content)
    #   openrouter     -> @openrouter/ai-sdk-provider (usage.include, text blocks, referer/title)
    #   anthropic      -> @ai-sdk/anthropic (Messages API + anthropic-beta)
    #   codex          -> ChatGPT Responses API (subscription OAuth)
    flavor: str = "openai_compat"
    api_key: str = ""
    extra_headers: tuple[tuple[str, str], ...] = ()
    # "api" uses api_key_env; "oauth" uses OpenCode auth.json via OauthStore.
    auth: str = "api"
    oauth_provider: str = ""
    # False for a local box: no subscription to burn, so the cache guard must
    # not halt a session just because the box does not report cache hits.
    metered: bool = True
    # Prepaid API budget in USD. None means the vendor reports headroom itself.
    budget_usd: float | None = None


@dataclass(frozen=True)
class CatalogSpec:
    source_url: str = "https://models.dev/api.json"
    refresh_interval_seconds: int = 1800
    cache_filename: str = "models-dev-catalog.json"
    require_tool_call: bool = True
    provider_backends: tuple[tuple[str, str], ...] = (
        ("anthropic", "anthropic"),
        ("openai", "openai"),
        ("xai", "xai"),
    )


# What OpenCode 1.18.x sends. Used only when the client did not identify itself
# as OpenCode (e.g. curl); otherwise the client's own UA is forwarded verbatim.
DEFAULT_USER_AGENT = "opencode/1.18.32 ai-sdk/provider-utils/4.0.23 runtime/bun/1.3.14"


@dataclass(frozen=True)
class Settings:
    host: str = "127.0.0.1"
    user_agent: str = DEFAULT_USER_AGENT
    port: int = 8110
    public_base_url: str = "http://127.0.0.1:8110/v1"
    account_origin: str = "http://127.0.0.1:8110"
    data_dir: Path = field(default_factory=lambda: ROOT / "data")
    admin_token: str = ""
    requests_per_minute: int = 60
    default_daily_token_cap: int = 1_500_000
    global_daily_token_cap: int = 10_000_000
    max_body_bytes: int = 4 * 1024 * 1024
    full_rollout_jsonl: bool = True
    persistence_queue_size: int = 32
    # Caching can vanish without any error and bill full price every turn. These
    # bound how much evidence we require before halting a session outright.
    cache_guard_block: bool = True
    cache_guard_min_prompt_tokens: int = 20_000
    cache_guard_consecutive: int = 3
    cache_guard_wasted_tokens: int = 150_000
    backends: dict[str, BackendSpec] = field(default_factory=dict)
    models: tuple[ModelSpec, ...] = ()
    oauth_file: Path | None = None
    # provider -> (credentials path, key) read-only fallbacks for shared OAuth
    # clients, e.g. anthropic = ["~/.claude/.credentials.json", "customAuth"]
    oauth_fallbacks: tuple[tuple[str, tuple[Path, str]], ...] = ()
    catalog: CatalogSpec = field(default_factory=CatalogSpec)
    claude_version: str = "2.1.283"
    grok_version: str = "1.0.40"
    opencode_version: str = "1.18.32"
    decider_url: str = ""

    @property
    def db_path(self) -> Path:
        return self.data_dir / "frack.db"

    @property
    def jsonl_path(self) -> Path:
        return self.data_dir / "rollouts.jsonl.gz"

    @property
    def access_log_path(self) -> Path:
        return self.data_dir / "access.jsonl"

    @property
    def public_origin(self) -> str:
        base = self.public_base_url
        return base[:-3] if base.endswith("/v1") else base


def is_local_base(url: str) -> bool:
    """True for loopback and RFC1918 hosts. Those boxes are not a billed plan."""
    host = (urlsplit(url).hostname or "").lower().rstrip(".")
    if host in {"localhost", "localhost.localdomain"} or host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return bool(ip.is_private or ip.is_loopback or ip.is_link_local)


def metered_for(spec: dict[str, Any], base_url: str) -> bool:
    """Explicit `metered` wins. Otherwise a local URL is unmetered.

    A future backend on a private address must not inherit the paid-plan cache
    halt just because nobody set the flag. A public URL stays protected.
    """
    if "metered" in spec:
        return bool(spec.get("metered"))
    return not is_local_base(base_url)


def config_path() -> Path:
    env = os.environ.get("FRACK_CONFIG")
    if env:
        return Path(env)
    candidate = ROOT / "config.toml"
    if candidate.exists():
        return candidate
    home = Path.home() / ".config" / "frack-router" / "config.toml"
    if home.exists():
        return home
    return ROOT / "config.example.toml"


def _load_toml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("rb") as f:
        return tomllib.load(f)


def _env(name: str) -> str:
    return os.environ.get(name, "") if name else ""


def _budget_usd(value: Any) -> float | None:
    if value in (None, "", 0, 0.0):
        return None
    try:
        budget = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"budget_usd must be a positive number, got {value!r}") from None
    if budget <= 0:
        return None
    return budget


def load_settings(path: Path | None = None) -> Settings:
    path = path or config_path()
    raw = _load_toml(path)
    server = raw.get("server") or {}
    auth = raw.get("auth") or {}
    data = raw.get("data") or {}
    limits = raw.get("limits") or {}
    backends_raw = raw.get("backends") or {}
    models_raw = raw.get("models") or []
    catalog_raw = raw.get("catalog") or {}

    data_dir = Path(data.get("dir") or "data")
    if not data_dir.is_absolute():
        data_dir = ROOT / data_dir

    backends: dict[str, BackendSpec] = {}
    for name, spec in backends_raw.items():
        env_name = str(spec.get("api_key_env") or "")
        key = _env(env_name)
        base_url = str(spec.get("base_url") or "").rstrip("/")
        btype = str(spec.get("type") or "openai_compat")
        flavor = str(spec.get("flavor") or ("anthropic" if btype == "anthropic" else "openai_compat"))
        headers = {str(k): str(v) for k, v in (spec.get("headers") or {}).items()}
        auth_mode = str(spec.get("auth") or "api")
        oauth_provider = str(spec.get("oauth_provider") or (name if auth_mode == "oauth" else ""))
        backends[name] = BackendSpec(
            name=name,
            type=btype,
            base_url=base_url,
            api_key_env=env_name,
            flavor=flavor,
            api_key=key,
            extra_headers=tuple(headers.items()),
            auth=auth_mode,
            oauth_provider=oauth_provider,
            metered=metered_for(spec, base_url),
            budget_usd=_budget_usd(spec.get("budget_usd")),
        )

    models = tuple(
        ModelSpec(
            id=str(m["id"]),
            name=str(m.get("name") or m["id"]),
            backend=str(m["backend"]),
            upstream_id=str(m.get("upstream_id") or m["id"]),
            context=int(m.get("context") or 128000),
            output=int(m.get("output") or 16384),
            extra=tuple((m.get("extra") or {}).items()),
            reasoning=bool(m.get("reasoning", False)),
            variants=tuple(
                (str(name), dict(options))
                for name, options in (m.get("variants") or {}).items()
                if isinstance(options, dict)
            ),
            admin_only=bool(m.get("admin_only", False)),
            manual_owner=int(m["manual_owner"]) if "manual_owner" in m else None,
        )
        for m in models_raw
    )
    for m in models:
        if m.backend not in backends:
            raise ValueError(f"model {m.id} references unknown backend {m.backend}")

    source_url = str(catalog_raw.get("source_url") or "https://models.dev/api.json")
    parsed_source = urlsplit(source_url)
    if (
        parsed_source.scheme != "https"
        or not parsed_source.hostname
        or parsed_source.username is not None
        or parsed_source.password is not None
    ):
        raise ValueError("catalog.source_url must be an HTTPS URL without credentials")
    cache_filename = str(catalog_raw.get("cache_filename") or "models-dev-catalog.json")
    if (
        Path(cache_filename).name != cache_filename
        or not cache_filename
        or len(cache_filename) > 128
        or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for char in cache_filename)
    ):
        raise ValueError("catalog.cache_filename must be a filename under data.dir")
    provider_backends_raw = catalog_raw.get("provider_backends") or {
        "anthropic": "anthropic",
        "openai": "openai",
        "xai": "xai",
    }
    if not isinstance(provider_backends_raw, dict):
        raise ValueError("catalog.provider_backends must be a table")
    allowed_provider_backends = {
        "anthropic": "anthropic",
        "openai": "openai",
        "xai": "xai",
        "google": "google",
        "groq": "groq",
        "openrouter": "openrouter",
        "antigravity": "antigravity",
    }
    provider_backends = tuple(
        (str(provider), str(backend))
        for provider, backend in provider_backends_raw.items()
    )
    if not provider_backends or any(
        allowed_provider_backends.get(provider) != backend
        for provider, backend in provider_backends
    ):
        raise ValueError(
            "catalog.provider_backends must map supported providers to same-named backends"
        )
    for provider, backend in provider_backends:
        if backend not in backends:
            raise ValueError(f"catalog provider {provider} references unknown backend {backend}")
    refresh_interval = int(catalog_raw.get("refresh_interval_seconds", 1800))
    if refresh_interval < 1:
        raise ValueError("catalog.refresh_interval_seconds must be positive")
    require_tool_call = catalog_raw.get("require_tool_call", True)
    if not isinstance(require_tool_call, bool):
        raise ValueError("catalog.require_tool_call must be a boolean")
    catalog = CatalogSpec(
        source_url=source_url,
        refresh_interval_seconds=refresh_interval,
        cache_filename=cache_filename,
        require_tool_call=require_tool_call,
        provider_backends=provider_backends,
    )
    used_backends = {m.backend for m in models}
    oauth_raw = str(auth.get("oauth_file") or "").strip()
    oauth_file = Path(oauth_raw) if oauth_raw else None
    if oauth_file and not oauth_file.is_absolute():
        oauth_file = ROOT / oauth_file
    fallbacks: list[tuple[str, tuple[Path, str]]] = []
    for provider, entry in (auth.get("oauth_fallbacks") or {}).items():
        if not isinstance(entry, list) or len(entry) != 2:
            raise ValueError(
                f"auth.oauth_fallbacks.{provider} must be [path, key]"
            )
        path = Path(str(entry[0])).expanduser()
        if not path.is_absolute():
            raise ValueError(f"auth.oauth_fallbacks.{provider} path must be absolute")
        fallbacks.append((str(provider), (path, str(entry[1]))))
    for name in used_backends:
        backend = backends[name]
        if backend.auth == "oauth":
            if not oauth_file:
                log.warning("backend %s uses oauth but auth.oauth_file is unset; models on it will 503", name)
            continue
        if not backend.api_key and not backend.base_url.startswith("http://"):
            log.warning(
                "backend %s has no API key (%s unset); models on it will 503",
                name,
                backend.api_key_env,
            )

    admin_token = _env(str(auth.get("admin_token_env") or "FRACK_ADMIN_TOKEN"))
    if not admin_token:
        log.warning("FRACK_ADMIN_TOKEN unset; /admin endpoints are disabled")

    persistence_queue_size = int(data.get("persistence_queue_size", 32))
    if persistence_queue_size < 1:
        raise ValueError("data.persistence_queue_size must be positive")

    return Settings(
        host=str(server.get("host") or "127.0.0.1"),
        user_agent=str(raw.get("upstream", {}).get("user_agent") or DEFAULT_USER_AGENT),
        port=int(server.get("port") or 8110),
        public_base_url=str(
            server.get("public_base_url") or "http://127.0.0.1:8110/v1"
        ).rstrip("/"),
        account_origin=str(
            server.get("account_origin") or "http://127.0.0.1:8110"
        ).rstrip("/"),
        data_dir=data_dir,
        admin_token=admin_token,
        requests_per_minute=int(limits.get("requests_per_minute") or 60),
        default_daily_token_cap=int(limits.get("default_daily_token_cap", 1_500_000)),
        global_daily_token_cap=int(limits.get("global_daily_token_cap", 10_000_000)),
        max_body_bytes=int(limits.get("max_body_bytes") or 4 * 1024 * 1024),
        full_rollout_jsonl=bool(data.get("full_rollout_jsonl", True)),
        persistence_queue_size=persistence_queue_size,
        cache_guard_block=bool(limits.get("cache_guard_block", True)),
        cache_guard_min_prompt_tokens=int(limits.get("cache_guard_min_prompt_tokens", 20_000)),
        cache_guard_consecutive=int(limits.get("cache_guard_consecutive", 3)),
        cache_guard_wasted_tokens=int(limits.get("cache_guard_wasted_tokens", 150_000)),
        backends=backends,
        models=models,
        oauth_file=oauth_file,
        oauth_fallbacks=tuple(fallbacks),
        catalog=catalog,
        claude_version=str((raw.get("client_identity") or {}).get("claude_version") or "2.1.283"),
        grok_version=str((raw.get("client_identity") or {}).get("grok_version") or "1.0.40"),
        opencode_version=str((raw.get("client_identity") or {}).get("opencode_version") or "1.18.32"),
        decider_url=_env("FRACK_DECIDER_URL").rstrip("/"),
    )
