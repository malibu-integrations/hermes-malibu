"""Malibu provider profile for Hermes Agent.

Malibu (https://malibu.tech) serves uncensored, hardware-attested Intel TDX /
NVIDIA TEE, and frontier models from one OpenAI-compatible Chat Completions API
at https://api.malibu.tech/v1.

What this plugin does:

* Registers the ``malibu`` model provider profile (aliases ``malibu-ai``,
  ``malibu-tech``) at import via ``providers.register_provider`` and adds
  nothing else (no tools, hooks, middleware, commands, shell calls, or local
  file access).
* Reads the live catalog from ``GET {base_url}/models`` (10-minute TTL, cached
  per ``(base_url, api_key)`` bucket) and filters to active, tool-capable chat
  models, exposing exact context windows, max output tokens, and per-model
  supported reasoning efforts. Models that require client-sealed RFC 9458 EHBP
  (``-tee`` IDs or ``capabilities.ehbp`` / ``capabilities.ehbp_required``) are
  excluded on plain HTTPS endpoints and shown when ``MALIBU_BASE_URL`` points
  at a loopback proxy such as ``http://127.0.0.1:8473/v1``.
* Refuses all HTTP redirects on catalog requests so ``MALIBU_API_KEY`` never
  leaves the endpoint host, and sends ``Authorization`` headers only over HTTPS
  or loopback HTTP.
* Translates Hermes reasoning levels to ``reasoning_effort`` only when supported
  by the selected model.
* ``hermes auth add malibu`` signs in through the browser (RFC 8628 device
  authorization at ``{base_url}/auth/device/*``): it shows a code, opens
  ``malibu.tech/console/connect``, waits for the buyer to approve, and saves
  the API key Malibu issues into Hermes's credential pool. Pass ``--api-key``
  or ``--type api-key`` to paste a key instead; ``MALIBU_API_KEY`` still works.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import webbrowser
from typing import Any, NamedTuple

from providers import register_provider
from providers.base import ProviderProfile

__version__ = "1.1.1"

logger = logging.getLogger(__name__)

PROVIDER_ID = "malibu"
API_KEY_ENV = "MALIBU_API_KEY"
BASE_URL_ENV = "MALIBU_BASE_URL"
BASE_URL = "https://api.malibu.tech/v1"
SIGNUP_URL = "https://malibu.tech/console/keys"

CATALOG_TTL_SECONDS = 600.0
FAILURE_BACKOFF_SECONDS = 30.0
MAX_CATALOG_BYTES = 4 * 1024 * 1024
MAX_CACHE_BUCKETS = 32

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_WIRE_EFFORTS: dict[str, str] = {
    "none": "none",
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "max",
    "ultra": "max",
}


class _ModelMeta(NamedTuple):
    context_window: int
    max_output_tokens: int
    supports_vision: bool
    supports_reasoning: bool
    reasoning_efforts: tuple[str, ...]


# Verified against GET https://api.malibu.tech/v1/models.
FALLBACK_METADATA: dict[str, _ModelMeta] = {
    "zai-org/glm-5.3-flash-uncensored": _ModelMeta(
        200_000, 65_536, False, True, ("none", "low", "medium", "high", "max")
    ),
    "deepseek/deepseek-v4.1-flash": _ModelMeta(
        1_048_576, 131_072, True, True, ("low", "medium", "high")
    ),
    "deepseek/deepseek-v4.1-flash-uncensored": _ModelMeta(
        1_048_576, 131_072, True, True, ("low", "medium", "high")
    ),
    "google/gemini-4-neon": _ModelMeta(
        1_000_000, 65_536, True, True, ("low", "medium", "high")
    ),
    "anthropic/claude-opus-5.5": _ModelMeta(
        200_000, 64_000, True, True, ("low", "medium", "high")
    ),
    "anthropic/claude-sonnet-5.5": _ModelMeta(
        200_000, 64_000, True, True, ("low", "medium", "high")
    ),
    "anthropic/claude-fable-5.2": _ModelMeta(
        200_000, 64_000, True, True, ("low", "medium", "high")
    ),
    "openai/gpt-6.2-astra": _ModelMeta(
        400_000, 128_000, True, True, ("none", "low", "medium", "high", "xhigh")
    ),
    "moonshotai/kimi-k3.1-pro-uncensored": _ModelMeta(
        1_048_576, 131_072, True, True, ("low", "high", "max")
    ),
    "zai-org/glm-5.3-uncensored": _ModelMeta(
        1_048_576, 131_072, False, True, ("low", "medium", "high")
    ),
    "qwen/qwen-4-35b-a3b-uncensored": _ModelMeta(
        1_048_576, 131_072, True, True, ("none", "low", "high", "xhigh", "max")
    ),
    "qwen/qwen3.8-27b": _ModelMeta(
        1_024_000, 235_929, True, True, ("low", "medium", "high")
    ),
}

FALLBACK_MODELS: tuple[str, ...] = tuple(FALLBACK_METADATA.keys())

_ALIAS_TO_PREFERRED: dict[str, str] = {
    "solstice-ai/glm-5.3-flash-uncensored-mlx-oq4e-dflash2": "zai-org/glm-5.3-flash-uncensored",
    "glm-5.3-flash-uncensored": "zai-org/glm-5.3-flash-uncensored",
    "z-ai/glm-5.3-flash-uncensored": "zai-org/glm-5.3-flash-uncensored",
    "gemini-4-neon": "google/gemini-4-neon",
    "gpt-6.2-astra": "openai/gpt-6.2-astra",
    "qwen-4-35b-a3b-uncensored": "qwen/qwen-4-35b-a3b-uncensored",
    "qwen3.8-27b": "qwen/qwen3.8-27b",
}

_FALLBACK_BY_KEY: dict[str, _ModelMeta] = {}
for _mid, _meta in FALLBACK_METADATA.items():
    _FALLBACK_BY_KEY[_mid] = _meta
    _FALLBACK_BY_KEY[_mid.lower()] = _meta
for _alias, _target in _ALIAS_TO_PREFERRED.items():
    if _target in FALLBACK_METADATA:
        _FALLBACK_BY_KEY[_alias] = FALLBACK_METADATA[_target]

DEFAULT_AUX_MODEL = "deepseek/deepseek-v4.1-flash"
PREFERRED_AUX_MODELS: tuple[str, ...] = (
    "deepseek/deepseek-v4.1-flash",
    "zai-org/glm-5.3-flash-uncensored",
    "qwen/qwen3.8-27b",
)


def _secret(name: str) -> str | None:
    """Read a secret through Hermes's profile-aware secret scope."""
    from agent.secret_scope import get_secret

    return get_secret(name)


def _user_agent() -> str:
    """Return Hermes's published User-Agent, with a plugin-specific fallback."""
    try:
        from hermes_cli.version_info import hermes_user_agent

        ua = hermes_user_agent()
        if isinstance(ua, str) and ua.strip():
            return ua.strip()
    except Exception as exc:  # noqa: BLE001 - optional host helper
        logger.debug("malibu: using fallback user-agent (%s)", type(exc).__name__)
    return f"hermes-malibu/{__version__}"


def _positive_int(value: Any) -> int | None:
    """Return *value* if strictly a positive int (never a bool)."""
    return value if type(value) is int and value > 0 else None


def _normalize_base_url(base_url: str | None) -> str:
    raw = (base_url or "").strip()
    return (raw or BASE_URL).rstrip("/")


def _is_safe_http_url(url: str) -> bool:
    """Allow only http/https URLs with a hostname and no embedded credentials."""
    try:
        parsed = urllib.parse.urlsplit(url)
        _ = parsed.port
    except ValueError:
        return False
    if parsed.scheme.lower() not in ("https", "http") or not parsed.hostname:
        return False
    return parsed.username is None and parsed.password is None


def _is_loopback_base_url(base_url: str) -> bool:
    """True for safe http/https URLs targeting localhost, 127.0.0.1, or ::1."""
    if not _is_safe_http_url(base_url):
        return False
    parsed = urllib.parse.urlsplit(base_url)
    host = (parsed.hostname or "").lower().rstrip(".")
    return host in _LOOPBACK_HOSTS


def _can_send_auth(url: str) -> bool:
    """Permit Authorization header only on HTTPS or loopback HTTP endpoints."""
    try:
        parsed = urllib.parse.urlsplit(url)
    except ValueError:
        return False
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower().rstrip(".")
    return scheme == "https" or (scheme == "http" and host in _LOOPBACK_HOSTS)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse HTTP redirects so credentials never follow a redirect."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def _preferred_model_id(entry: dict[str, Any]) -> str:
    """Resolve canonical ID, mapping Solstice GLM-5.3-Flash alias to zai-org/."""
    raw_id = entry.get("id")
    if not isinstance(raw_id, str) or not raw_id.strip():
        return ""
    model_id = raw_id.strip()
    aliases = entry.get("aliases")
    if isinstance(aliases, list):
        for alias in aliases:
            if isinstance(alias, str) and alias.strip() == "zai-org/glm-5.3-flash-uncensored":
                return "zai-org/glm-5.3-flash-uncensored"
    return _ALIAS_TO_PREFERRED.get(model_id.lower(), model_id)


def _is_ehbp_only(entry: dict[str, Any]) -> bool:
    """True when a catalog entry requires client-sealed RFC 9458 EHBP."""
    caps = entry.get("capabilities")
    if isinstance(caps, dict) and (
        caps.get("ehbp_required") is True or caps.get("ehbp") is True
    ):
        return True
    if _preferred_model_id(entry).lower().endswith("-tee"):
        return True
    raw_id = entry.get("id")
    return isinstance(raw_id, str) and raw_id.strip().lower().endswith("-tee")


def _is_agent_chat_model(entry: dict[str, Any], *, allow_ehbp: bool = False) -> bool:
    """True when a catalog entry is an available, tool-capable chat model."""
    if not _preferred_model_id(entry):
        return False
    if entry.get("available") is False:
        return False
    caps = entry.get("capabilities")
    if isinstance(caps, dict) and caps.get("tools") is False:
        return False
    if not allow_ehbp and _is_ehbp_only(entry):
        return False
    return True


def _extract_context_length(entry: dict[str, Any]) -> int | None:
    caps = entry.get("capabilities")
    if isinstance(caps, dict):
        for key in ("context_length", "max_context_tokens"):
            val = _positive_int(caps.get(key))
            if val is not None:
                return val
    for key in ("context_length", "max_context_tokens"):
        val = _positive_int(entry.get(key))
        if val is not None:
            return val
    return None


def _extract_max_output_tokens(entry: dict[str, Any]) -> int | None:
    caps = entry.get("capabilities")
    if isinstance(caps, dict):
        val = _positive_int(caps.get("max_output_tokens"))
        if val is not None:
            return val
    return _positive_int(entry.get("max_output_tokens"))


def _extract_efforts(entry: dict[str, Any]) -> tuple[str, ...] | None:
    caps = entry.get("capabilities")
    if not isinstance(caps, dict):
        return None
    if caps.get("reasoning") is False:
        return ()
    raw = caps.get("supported_reasoning_efforts")
    if isinstance(raw, list):
        efforts = tuple(str(e).strip() for e in raw if isinstance(e, str) and str(e).strip())
        return efforts or ()
    if caps.get("reasoning") is True:
        return ("low", "medium", "high")
    return None


def _fetch_catalog_entries(
    base_url: str, api_key: str | None, timeout: float
) -> list[dict[str, Any]] | None:
    """Fetch ``GET {base_url}/models`` without following redirects."""
    url = f"{_normalize_base_url(base_url)}/models"
    if not _is_safe_http_url(url):
        return None

    request = urllib.request.Request(url)
    request.add_header("Accept", "application/json")
    request.add_header("User-Agent", _user_agent())
    if api_key and _can_send_auth(url):
        request.add_header("Authorization", f"Bearer {api_key}")

    try:
        with _OPENER.open(request, timeout=timeout) as response:
            raw = response.read(MAX_CATALOG_BYTES + 1)
    except Exception as exc:  # noqa: BLE001 - catalog errors must not crash Hermes
        close = getattr(exc, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001
                pass
        logger.debug("malibu: catalog fetch failed: %s", type(exc).__name__)
        return None

    if len(raw) > MAX_CATALOG_BYTES:
        logger.debug("malibu: catalog response exceeded %d bytes", MAX_CATALOG_BYTES)
        return None

    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.debug("malibu: catalog JSON parse failed: %s", type(exc).__name__)
        return None

    items = payload.get("data") if isinstance(payload, dict) else payload
    if not isinstance(items, list):
        return None

    return [
        item
        for item in items
        if isinstance(item, dict) and _preferred_model_id(item)
    ]


class _CatalogSnapshot(NamedTuple):
    models: tuple[str, ...]
    by_id: dict[str, dict[str, Any]]
    fetched_at: float


def _build_snapshot(
    entries: list[dict[str, Any]], *, allow_ehbp: bool = False
) -> _CatalogSnapshot | None:
    by_id: dict[str, dict[str, Any]] = {}
    agentic_order: list[str] = []
    seen_agentic: set[str] = set()

    for entry in entries:
        preferred = _preferred_model_id(entry)
        if not preferred:
            continue

        keys: list[str] = [preferred]
        raw_id = entry.get("id")
        if isinstance(raw_id, str) and raw_id.strip():
            keys.append(raw_id.strip())
        aliases = entry.get("aliases")
        if isinstance(aliases, list):
            for alias in aliases:
                if isinstance(alias, str) and alias.strip():
                    keys.append(alias.strip())

        for key in keys:
            by_id.setdefault(key, entry)
            by_id.setdefault(key.lower(), entry)

        if _is_agent_chat_model(entry, allow_ehbp=allow_ehbp) and preferred not in seen_agentic:
            seen_agentic.add(preferred)
            agentic_order.append(preferred)

    if not agentic_order:
        return None

    featured = [m for m in FALLBACK_MODELS if m in seen_agentic]
    featured_set = set(featured)
    remaining = [m for m in agentic_order if m not in featured_set]
    return _CatalogSnapshot(
        models=tuple(featured + remaining),
        by_id=by_id,
        fetched_at=time.monotonic(),
    )


def _cache_key(base_url: str, api_key: str | None) -> str:
    norm = _normalize_base_url(base_url)
    if not api_key:
        return f"{norm}|anon"
    digest = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]
    return f"{norm}|{digest}"


class _CatalogCache:
    """Process-wide TTL catalog cache isolated by ``(base_url, api_key)``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._snapshots: dict[str, _CatalogSnapshot] = {}
        self._warming: set[str] = set()
        self._last_failed: dict[str, float] = {}

    def get(
        self, base_url: str, api_key: str | None, *, allow_stale: bool = False
    ) -> tuple[_CatalogSnapshot | None, bool]:
        key = _cache_key(base_url, api_key)
        with self._lock:
            snap = self._snapshots.get(key)
        if snap is None:
            return None, False
        fresh = (time.monotonic() - snap.fetched_at) < CATALOG_TTL_SECONDS
        if fresh:
            return snap, True
        return (snap if allow_stale else None), False

    def refresh(
        self, base_url: str, api_key: str | None, timeout: float = 8.0
    ) -> _CatalogSnapshot | None:
        key = _cache_key(base_url, api_key)
        try:
            entries = _fetch_catalog_entries(base_url, api_key, timeout)
            allow_ehbp = _is_loopback_base_url(_normalize_base_url(base_url))
            snapshot = (
                _build_snapshot(entries, allow_ehbp=allow_ehbp)
                if entries is not None
                else None
            )
            with self._lock:
                if snapshot is not None:
                    self._snapshots[key] = snapshot
                    self._last_failed.pop(key, None)
                    self._evict_locked()
                else:
                    self._last_failed[key] = time.monotonic()
            return snapshot
        finally:
            with self._lock:
                self._warming.discard(key)

    def _evict_locked(self) -> None:
        while len(self._snapshots) > MAX_CACHE_BUCKETS:
            oldest_key = min(
                self._snapshots, key=lambda k: self._snapshots[k].fetched_at
            )
            self._snapshots.pop(oldest_key, None)
            self._last_failed.pop(oldest_key, None)

    def _warm(self, base_url: str, api_key: str | None) -> None:
        key = _cache_key(base_url, api_key)
        now = time.monotonic()
        with self._lock:
            if key in self._warming:
                return
            last_fail = self._last_failed.get(key)
            if last_fail is not None and (now - last_fail) < FAILURE_BACKOFF_SECONDS:
                return
            self._warming.add(key)
        threading.Thread(
            target=self.refresh,
            args=(base_url, api_key),
            name="malibu-catalog-warm",
            daemon=True,
        ).start()

    def current_snapshot(self, base_url: str) -> _CatalogSnapshot | None:
        resolved_base = _normalize_base_url(_secret(BASE_URL_ENV) or base_url)
        api_key = _secret(API_KEY_ENV)
        snap, fresh = self.get(resolved_base, api_key, allow_stale=True)
        if not fresh:
            self._warm(resolved_base, api_key)
        return snap

    def lookup(self, model: str | None, *, base_url: str) -> dict[str, Any] | None:
        raw = str(model or "").strip()
        if not raw:
            return None
        snap = self.current_snapshot(base_url)
        if snap is None:
            return None
        return snap.by_id.get(raw) or snap.by_id.get(raw.lower())

    def invalidate(self) -> None:
        with self._lock:
            self._snapshots.clear()
            self._last_failed.clear()


_CATALOG = _CatalogCache()


def _fallback_meta(model: str | None) -> _ModelMeta | None:
    raw = str(model or "").strip()
    if not raw:
        return None
    return _FALLBACK_BY_KEY.get(raw) or _FALLBACK_BY_KEY.get(raw.lower())


def _wire_reasoning_effort(reasoning_config: Any, supported: tuple[str, ...] | None) -> str | None:
    if not isinstance(reasoning_config, dict):
        return None
    if reasoning_config.get("enabled") is False:
        return None
    effort = str(reasoning_config.get("effort") or "").strip().lower()
    if not effort:
        return None
    mapped = _WIRE_EFFORTS.get(effort)
    if not mapped:
        return None
    if supported == ():
        return None
    if supported and mapped not in supported:
        for candidate in ("high", "medium", "low"):
            if candidate in supported:
                return candidate
        return supported[-1]
    return mapped


def _supported_kwargs(cls: type, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Drop ProviderProfile fields an older Hermes build does not define."""
    try:
        known = {f.name for f in dataclasses.fields(cls)}
    except TypeError:  # pragma: no cover
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in known}


class MalibuProfile(ProviderProfile):
    """Malibu OpenAI-compatible router profile."""

    def fetch_models(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 8.0,
    ) -> list[str] | None:
        key = (api_key.strip() if isinstance(api_key, str) else "") or _secret(API_KEY_ENV)
        caller_base = (base_url or "").strip().rstrip("/")
        default_base = self.base_url.rstrip("/")
        if caller_base and caller_base != default_base:
            url = caller_base
        else:
            url = _normalize_base_url(_secret(BASE_URL_ENV) or default_base)
        snap, fresh = _CATALOG.get(url, key)
        if not fresh or snap is None:
            snap = _CATALOG.refresh(url, key, timeout=timeout)
        return list(snap.models) if snap and snap.models else None

    def invalidate_catalog_cache(self) -> None:
        _CATALOG.invalidate()

    def get_model_context_length(self, model: str) -> int | None:
        entry = _CATALOG.lookup(model, base_url=self.base_url)
        if entry is not None:
            ctx = _extract_context_length(entry)
            if ctx is not None:
                return ctx
        meta = _fallback_meta(model)
        return meta.context_window if meta is not None else None

    def get_max_tokens(self, model: str | None) -> int | None:
        entry = _CATALOG.lookup(model, base_url=self.base_url)
        if entry is not None:
            out = _extract_max_output_tokens(entry)
            if out is not None:
                return out
        meta = _fallback_meta(model)
        return meta.max_output_tokens if meta is not None else self.default_max_tokens

    def resolve_aux_model(self, *, vision: bool = False) -> str:
        snap = _CATALOG.current_snapshot(self.base_url)
        if snap is None:
            return DEFAULT_AUX_MODEL
        available = set(snap.models)
        for candidate in PREFERRED_AUX_MODELS:
            if candidate not in available:
                continue
            if vision:
                entry = snap.by_id.get(candidate) or {}
                caps = entry.get("capabilities")
                if isinstance(caps, dict) and caps.get("vision") is False:
                    continue
            return candidate
        return DEFAULT_AUX_MODEL

    def default_reasoning_config(self, model: str | None = None) -> dict | None:
        return None

    def supported_reasoning_efforts(
        self, model: str | None
    ) -> tuple[str, ...] | None:
        entry = _CATALOG.lookup(model, base_url=self.base_url)
        if entry is not None:
            efforts = _extract_efforts(entry)
            if efforts is not None:
                return efforts
        meta = _fallback_meta(model)
        if meta is not None:
            return meta.reasoning_efforts if meta.supports_reasoning else ()
        return None

    def build_api_kwargs_extras(
        self,
        *,
        reasoning_config: dict | None = None,
        model: str | None = None,
        **context: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        supported = self.supported_reasoning_efforts(model)
        effort = _wire_reasoning_effort(reasoning_config, supported)
        if not effort:
            return {}, {}
        return {}, {"reasoning_effort": effort}


# ── Browser sign-in: RFC 8628 device authorization ────────────────────────────

DEVICE_CLIENT_NAME = "hermes-agent"
DEVICE_GRANT_TYPE = "urn:ietf:params:oauth:grant-type:device_code"
DEVICE_HTTP_TIMEOUT_SECONDS = 15.0
DEVICE_MAX_WAIT_SECONDS = 900.0  # Malibu codes last 10 minutes; never wait past this
DEVICE_MAX_INTERVAL_SECONDS = 60
DEVICE_MAX_POLL_FAILURES = 3
MAX_DEVICE_RESPONSE_BYTES = 64 * 1024
DEVICE_POOL_SOURCE = "manual:malibu_device"
KEYS_URL = "https://malibu.tech/console/keys"

_CLIENT_NAME_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789._-")
_CONSOLE_BROWSERS = frozenset(
    {"w3m", "lynx", "links", "links2", "elinks", "www-browser", "browsh"}
)
_REMOTE_ENV_VARS = (
    "SSH_CLIENT", "SSH_TTY", "SSH_CONNECTION", "CODESPACES", "CLOUD_SHELL",
    "GITPOD_WORKSPACE_ID", "REPL_ID", "AWS_CLOUD9_USER",
)


def _device_client_name(label: str | None) -> str:
    """Name shown in Console and on the key: Malibu accepts [a-z0-9._-]{1,64}."""
    raw = (label or "").strip().lower()
    cleaned = "".join(c if c in _CLIENT_NAME_CHARS else "-" for c in raw)
    cleaned = cleaned.strip("-._")[:64].rstrip("-._")
    return cleaned or DEVICE_CLIENT_NAME


def _printable(value: Any, limit: int = 300) -> str:
    """Drop control characters so server text cannot drive the terminal."""
    text = str(value if value is not None else "")
    return "".join(c for c in text if c.isprintable())[:limit]


def _device_post(url: str, payload: dict[str, str], timeout: float) -> tuple[int, dict[str, Any]]:
    """POST JSON without following redirects; return (status, JSON object or {})."""
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), method="POST"
    )
    request.add_header("Accept", "application/json")
    request.add_header("Content-Type", "application/json")
    request.add_header("User-Agent", _user_agent())
    try:
        with _OPENER.open(request, timeout=timeout) as response:
            status, raw = response.status, response.read(MAX_DEVICE_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as exc:
        try:
            status, raw = exc.code, exc.read(MAX_DEVICE_RESPONSE_BYTES + 1)
        finally:
            exc.close()
    if len(raw) > MAX_DEVICE_RESPONSE_BYTES:
        return status, {}
    try:
        body = json.loads(raw.decode("utf-8")) if raw else {}
    except (UnicodeDecodeError, json.JSONDecodeError):
        body = {}
    return status, body if isinstance(body, dict) else {}


def _error_code(body: dict[str, Any]) -> str:
    """RFC 6749 ``error`` string, or the Malibu envelope's ``error.code``."""
    err = body.get("error")
    if isinstance(err, str):
        return err
    if isinstance(err, dict) and isinstance(err.get("code"), str):
        return err["code"]
    return ""


def _is_remote_session() -> bool:
    """SSH or a browser-only remote console: the link is printed, not opened."""
    return any(os.environ.get(var) for var in _REMOTE_ENV_VARS)


def _can_open_browser() -> bool:
    """False when ``webbrowser`` would start a text browser in this terminal."""
    browser_env = os.environ.get("BROWSER", "")
    if browser_env and os.path.basename(browser_env.split()[0]) in _CONSOLE_BROWSERS:
        return False
    if sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY") or browser_env
    ):
        return False
    try:
        controller = webbrowser.get()
    except Exception:  # noqa: BLE001 - no browser at all
        return False
    name = getattr(controller, "name", "") or getattr(controller, "basename", "") or ""
    return os.path.basename(str(name)) not in _CONSOLE_BROWSERS


def _open_browser(url: str, no_browser: bool) -> bool:
    if no_browser or _is_remote_session() or not _can_open_browser():
        return False
    try:
        return bool(webbrowser.open(url, new=2))
    except Exception:  # noqa: BLE001 - printing the link is enough
        return False


def _verification_link(value: Any) -> str:
    """Only an https link (or loopback http) from the server is shown or opened."""
    link = value.strip() if isinstance(value, str) else ""
    if not link or len(link) > 2048 or not link.isprintable():
        return ""
    return link if _is_safe_http_url(link) and _can_send_auth(link) else ""


def _pool_api():
    """Hermes's credential pool, or None on a Hermes without it (paste flow then)."""
    try:
        from agent.credential_pool import AUTH_TYPE_API_KEY, PooledCredential, load_pool
    except Exception:  # noqa: BLE001 - older Hermes
        return None
    return AUTH_TYPE_API_KEY, PooledCredential, load_pool


def _device_sign_in(args: Any) -> bool:
    pool_api = _pool_api()
    if pool_api is None:
        return False
    auth_type_api_key, pooled_credential, load_pool = pool_api

    base = _normalize_base_url(_secret(BASE_URL_ENV) or BASE_URL)
    start_url, poll_url = f"{base}/auth/device/start", f"{base}/auth/device/poll"
    if not (_is_safe_http_url(start_url) and _can_send_auth(start_url)):
        raise SystemExit(
            "Browser sign-in needs an https Malibu endpoint; MALIBU_BASE_URL is not one."
        )
    timeout = float(getattr(args, "timeout", None) or DEVICE_HTTP_TIMEOUT_SECONDS)
    if not timeout > 0:
        raise SystemExit("--timeout must be a positive number of seconds.")
    label = (getattr(args, "label", None) or "").strip()
    client_name = _device_client_name(label)

    try:
        status, body = _device_post(start_url, {"client_name": client_name}, timeout)
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"Could not reach Malibu to start sign-in ({type(exc).__name__}).") from None
    if status == 404:
        raise SystemExit(
            "Browser sign-in is not available on this Malibu endpoint yet. Run "
            "`hermes auth add malibu --type api-key` and paste a key from " + KEYS_URL + "."
        )
    if status == 429:
        raise SystemExit("Too many sign-in attempts from this network. Wait a minute and try again.")
    device_code = body.get("device_code")
    user_code = _printable(body.get("user_code"), 32)
    link = _verification_link(body.get("verification_uri_complete")) or _verification_link(
        body.get("verification_uri")
    )
    if status != 200 or not isinstance(device_code, str) or not device_code or not user_code or not link:
        raise SystemExit(f"Could not start Malibu sign-in (HTTP {status}).")
    interval = min(max(_positive_int(body.get("interval")) or 5, 1), DEVICE_MAX_INTERVAL_SECONDS)
    expires_in = min(float(_positive_int(body.get("expires_in")) or 600), DEVICE_MAX_WAIT_SECONDS)

    print("\nTo connect Hermes to your Malibu account, open:")
    print(f"  {link}")
    print(f"and check that the page shows this code: {user_code}")
    if _open_browser(link, bool(getattr(args, "no_browser", False))):
        print("(Opened in your browser.)")
    print("Waiting for you to approve it... (Ctrl+C to cancel)")

    deadline = time.monotonic() + expires_in
    poll_body = {"grant_type": DEVICE_GRANT_TYPE, "device_code": device_code}
    result: dict[str, Any] | None = None
    failures = 0
    try:
        while time.monotonic() < deadline:
            time.sleep(interval)
            try:
                status, body = _device_post(poll_url, poll_body, timeout)
            except Exception as exc:  # noqa: BLE001 - retry a blip, stop on a lasting failure
                failures += 1
                if failures >= DEVICE_MAX_POLL_FAILURES:
                    raise SystemExit(
                        f"Lost contact with Malibu while waiting ({type(exc).__name__}). "
                        "Nothing was saved; run `hermes auth add malibu` again."
                    ) from None
                continue
            failures = 0
            if status == 200:
                result = body
                break
            code = _error_code(body)
            if code == "authorization_pending" or status >= 500:
                continue
            if code == "slow_down" or status == 429:
                interval = min(interval + 5, DEVICE_MAX_INTERVAL_SECONDS)
                continue
            if code == "access_denied":
                raise SystemExit("Sign-in was denied in Malibu Console. Nothing was saved.")
            if code in ("expired_token", "invalid_grant"):
                raise SystemExit("That sign-in code expired. Run `hermes auth add malibu` again.")
            raise SystemExit(f"Malibu sign-in failed (HTTP {status}).")
    except KeyboardInterrupt:
        print("\nCancelled. Nothing was saved.")
        raise SystemExit(130) from None
    if result is None:
        raise SystemExit("Timed out waiting for approval. Run `hermes auth add malibu` again.")

    key = result.get("api_key") or result.get("access_token")
    if not isinstance(key, str) or not key or len(key) > 512 or not key.isprintable() or " " in key:
        raise SystemExit("Malibu approved the sign-in but returned no usable key. Nothing was saved.")
    pool = load_pool(PROVIDER_ID)
    entry = pooled_credential(
        provider=PROVIDER_ID,
        id=uuid.uuid4().hex[:6],
        label=label or client_name,
        auth_type=auth_type_api_key,
        priority=0,
        source=DEVICE_POOL_SOURCE,
        access_token=key,
        base_url=base,
    )
    entry = pool.add_entry(entry)
    wanted = getattr(args, "priority", None)
    if wanted is not None and hasattr(pool, "move_entry"):
        try:
            load_pool(PROVIDER_ID).move_entry(entry.id, int(wanted))
        except Exception:  # noqa: BLE001 - placement is best effort
            pass
    host = (urllib.parse.urlsplit(base).hostname or "").lower()
    where = KEYS_URL if host == "api.malibu.tech" else "Malibu Console API keys"
    print(
        f'\nHermes is connected to Malibu (credential "{_printable(entry.label, 64)}"). '
        f"Its key is listed as \"{client_name}\" in {where}, where you can revoke it."
    )
    return True


def auth_handler(action: str, args: Any) -> bool:
    """``hermes auth <action> malibu``: browser sign-in for ``add``; else Hermes's built-in path.

    ``add`` with ``--api-key`` or ``--type api-key`` keeps the paste flow, and
    ``status`` / ``logout`` / ``remove`` act on the pooled API-key row as for
    any API-key provider.
    """
    if action != "add":
        return False
    if (getattr(args, "api_key", None) or "").strip():
        return False
    if str(getattr(args, "auth_type", "") or "").strip().lower() in ("api-key", "api_key"):
        return False
    return _device_sign_in(args)


PROFILE_FIELDS: dict[str, Any] = {
    "name": PROVIDER_ID,
    "aliases": ("malibu-ai", "malibu-tech"),
    "display_name": "Malibu",
    "description": (
        "Malibu: OpenAI-compatible router for uncensored, Intel TDX / NVIDIA TEE, "
        "and frontier models (1M free tokens/day on GLM 5.3 Flash Uncensored)"
    ),
    "signup_url": SIGNUP_URL,
    "env_vars": (API_KEY_ENV, BASE_URL_ENV),
    "base_url": BASE_URL,
    "models_url": f"{BASE_URL}/models",
    "hostname": "api.malibu.tech",
    "hostnames": ("api.malibu.tech",),
    "models_dev_id": PROVIDER_ID,
    "auth_type": "api_key",
    "api_mode": "chat_completions",
    "supports_vision": True,
    "aggregator": True,
    "catalog_aliases": True,
    "default_aux_model": DEFAULT_AUX_MODEL,
    "auth_handler": auth_handler,
    "fallback_models": FALLBACK_MODELS,
    "model_capabilities": {
        model_id: {
            "context_window": meta.context_window,
            "max_output_tokens": meta.max_output_tokens,
            "supports_tools": True,
            "supports_vision": meta.supports_vision,
            "supports_reasoning": meta.supports_reasoning,
        }
        for model_id, meta in FALLBACK_METADATA.items()
    },
}

malibu = MalibuProfile(**_supported_kwargs(MalibuProfile, PROFILE_FIELDS))

register_provider(malibu)
