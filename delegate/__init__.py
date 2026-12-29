"""Standalone on-demand Malibu delegation plugin for Hermes Agent.

Keep Claude, GPT, or any other model as your primary Hermes model and delegate
individual uncensored, low-cost, or free-tier turns to Malibu on demand via the
``malibu_delegate`` tool. Non-streaming requests capture and return any inline
signed receipt metadata returned by Malibu alongside the completion.

This plugin uses the Python standard library only and lives separately from the
root ``model-provider`` catalog plugin so Hermes catalog validation stays
strictly isolated.
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

__version__ = "0.1.0"

logger = logging.getLogger(__name__)

TOOL_NAME = "malibu_delegate"
TOOLSET = "malibu"

API_KEY_ENV = "MALIBU_API_KEY"
BASE_URL_ENV = "MALIBU_BASE_URL"
DEFAULT_MODEL_ENV = "MALIBU_DELEGATE_MODEL"

DEFAULT_BASE_URL = "https://api.malibu.tech/v1"
DEFAULT_PRESET = "uncensored"
DEFAULT_MAX_TOKENS = 2048
MIN_MAX_TOKENS = 1
MAX_MAX_TOKENS = 32768
DEFAULT_TIMEOUT_SECONDS = 120.0
MAX_RESPONSE_BYTES = 4 * 1024 * 1024

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
ALLOWLISTED_HOSTS = frozenset(
    {"api.malibu.tech", "exchange.malibu.tech"} | _LOOPBACK_HOSTS
)
VALID_SORTS = ("latency", "throughput", "price", "privacy")

PRESET_MODELS: dict[str, str] = {
    "uncensored": "deepseek/deepseek-v4.1-flash-uncensored",
    "low_cost": "deepseek/deepseek-v4.1-flash",
    "free": "zai-org/glm-5.3-flash-uncensored",
}

MALIBU_DELEGATE_SCHEMA: dict[str, Any] = {
    "name": TOOL_NAME,
    "description": (
        "Delegate a single prompt turn to Malibu (https://api.malibu.tech/v1 or "
        "https://exchange.malibu.tech/v1) without changing your primary Hermes "
        "model. Useful for uncensored, low-cost, or free-tier turns. Runs "
        "non-streaming and returns the completion plus inline receipt headers "
        "and metadata."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "prompt": {
                "type": "string",
                "description": "User prompt to send to Malibu.",
            },
            "system": {
                "type": "string",
                "description": "Optional system instruction for the delegated turn.",
            },
            "model": {
                "type": "string",
                "description": (
                    "Optional explicit Malibu model ID. Overrides preset and "
                    "MALIBU_DELEGATE_MODEL."
                ),
            },
            "preset": {
                "type": "string",
                "enum": list(PRESET_MODELS.keys()),
                "default": DEFAULT_PRESET,
                "description": (
                    "Model preset when model is omitted: uncensored, low_cost, or free."
                ),
            },
            "base_url": {
                "type": "string",
                "description": (
                    "Optional endpoint override. Restricted to api.malibu.tech, "
                    "exchange.malibu.tech, loopback, or the host configured in "
                    "MALIBU_BASE_URL."
                ),
            },
            "sort": {
                "type": "string",
                "enum": list(VALID_SORTS),
                "description": "Optional X-Malibu-Sort candidate ranking header.",
            },
            "max_tokens": {
                "type": "integer",
                "default": DEFAULT_MAX_TOKENS,
                "minimum": MIN_MAX_TOKENS,
                "maximum": MAX_MAX_TOKENS,
                "description": "Maximum completion tokens (clamped to 1..32768).",
            },
            "temperature": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 2.0,
                "description": "Optional sampling temperature (clamped to 0.0..2.0).",
            },
            "free_only": {
                "type": "boolean",
                "default": False,
                "description": "When true, sends X-CE-Free-Only: true (Exchange $0 offers only).",
            },
            "include_receipt": {
                "type": "boolean",
                "default": True,
                "description": "Include inline receipt headers, decoded tuple, and metadata link.",
            },
        },
        "required": ["prompt"],
    },
}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse HTTP redirects so credentials never follow a redirect."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def _secret(name: str) -> str | None:
    """Read a secret through Hermes's profile-aware secret scope when available.

    Propagates UnscopedSecretError (or any other scope exception) instead of
    swallowing it. Falls back to os.environ only when agent.secret_scope cannot
    be imported.
    """
    try:
        from agent.secret_scope import get_secret
    except ImportError:
        return os.environ.get(name)
    return get_secret(name)


def _json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=False)


def _redact(text: str, api_key: str | None) -> str:
    out = str(text or "")
    if api_key:
        out = out.replace(api_key, "[REDACTED]")
    return out[:600]


def _normalize_base_url(base_url: str | None) -> str:
    raw = (base_url or "").strip()
    return (raw or DEFAULT_BASE_URL).rstrip("/")


def _parse_safe_http_url(url: str) -> urllib.parse.SplitResult | None:
    try:
        parsed = urllib.parse.urlsplit(url)
        _ = parsed.port
    except ValueError:
        return None
    if parsed.scheme.lower() not in ("https", "http") or not parsed.hostname:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    return parsed


def _is_loopback_host(host: str) -> bool:
    return host.lower().rstrip(".") in _LOOPBACK_HOSTS


def _can_send_auth(parsed: urllib.parse.SplitResult) -> bool:
    host = (parsed.hostname or "").lower().rstrip(".")
    return parsed.scheme.lower() == "https" or (
        parsed.scheme.lower() == "http" and _is_loopback_host(host)
    )


def _resolve_base_url(requested_base_url: Any) -> tuple[str | None, str | None]:
    """Validate and return (base_url, error_message)."""
    configured_raw = (_secret(BASE_URL_ENV) or "").strip()
    configured = _normalize_base_url(configured_raw or DEFAULT_BASE_URL)
    configured_parsed = _parse_safe_http_url(configured)
    if configured_parsed is None or not _can_send_auth(configured_parsed):
        return (
            None,
            f"Configured {BASE_URL_ENV} must use https:// (or loopback http://) with no embedded credentials.",
        )

    if requested_base_url is None or (
        isinstance(requested_base_url, str) and not requested_base_url.strip()
    ):
        return configured, None

    if not isinstance(requested_base_url, str):
        return None, "base_url must be a string."

    candidate = requested_base_url.strip().rstrip("/")
    parsed = _parse_safe_http_url(candidate)
    if parsed is None or not _can_send_auth(parsed):
        return (
            None,
            "base_url must use https:// (or loopback http://) with no embedded credentials.",
        )

    host = (parsed.hostname or "").lower().rstrip(".")
    configured_host = (configured_parsed.hostname or "").lower().rstrip(".")
    if host not in ALLOWLISTED_HOSTS and host != configured_host:
        return (
            None,
            (
                f"Refusing base_url host '{host}'. Allowed hosts are "
                "api.malibu.tech, exchange.malibu.tech, loopback, or the "
                f"host configured in {BASE_URL_ENV}."
            ),
        )
    return candidate, None


def _resolve_model(args: dict[str, Any]) -> tuple[str | None, str | None]:
    explicit = args.get("model")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip(), None

    env_default = (_secret(DEFAULT_MODEL_ENV) or "").strip()
    if env_default and "preset" not in args:
        return env_default, None

    preset_raw = args.get("preset", DEFAULT_PRESET)
    if not isinstance(preset_raw, str):
        return None, "preset must be a string."
    preset = preset_raw.strip().lower()
    if preset not in PRESET_MODELS:
        return (
            None,
            f"Unknown preset '{preset}'. Expected one of: {', '.join(PRESET_MODELS)}.",
        )
    return PRESET_MODELS[preset], None


def _clamp_max_tokens(raw: Any) -> int:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return DEFAULT_MAX_TOKENS
    return max(MIN_MAX_TOKENS, min(MAX_MAX_TOKENS, int(raw)))


def _clamp_temperature(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    return max(0.0, min(2.0, float(raw)))


def _decode_receipt_tuple(header_value: str) -> dict[str, Any] | None:
    """Decode the JSON tuple segment of `<b64(tuple)>.<b64(sig)>`."""
    if not header_value or "." not in header_value:
        return None
    tuple_part = header_value.split(".", 1)[0].strip()
    if not tuple_part:
        return None
    padded = tuple_part + ("=" * (-len(tuple_part) % 4))
    for decoder in (base64.b64decode, base64.urlsafe_b64decode):
        try:
            raw = decoder(padded)
            parsed = json.loads(raw.decode("utf-8"))
        except (binascii.Error, ValueError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _header_ci(headers: Any, name: str) -> str | None:
    if headers is None:
        return None
    val = headers.get(name)
    if isinstance(val, str) and val.strip():
        return val.strip()
    target = name.lower()
    if hasattr(headers, "items"):
        for k, v in headers.items():
            if isinstance(k, str) and k.lower() == target and isinstance(v, str) and v.strip():
                return v.strip()
    return None


def _extract_receipt(
    headers: Any,
    response_body: dict[str, Any],
    base_url: str,
) -> dict[str, Any]:
    request_id = _header_ci(headers, "X-Request-ID")
    provider_id = _header_ci(headers, "X-Provider-Id")
    signed_header = _header_ci(headers, "X-MacProvider-Receipt")
    receipt_decoded = _decode_receipt_tuple(signed_header) if signed_header else None

    exchange_receipt: dict[str, Any] | None = None
    for key in ("exchange_receipt", "receipt"):
        candidate = response_body.get(key)
        if isinstance(candidate, dict):
            exchange_receipt = candidate
            break

    parsed = _parse_safe_http_url(base_url)
    host = (parsed.hostname or "").lower().rstrip(".") if parsed else ""
    metadata_url: str | None = None
    if request_id and host == "api.malibu.tech":
        metadata_url = f"{base_url}/receipts/{urllib.parse.quote(request_id, safe='')}"

    note = (
        "X-MacProvider-Receipt is issued on roughly a quarter to a third of "
        "non-streaming POST /v1/chat/completions responses. Offline "
        "verification of current receipts is pending a verifier update; keep "
        "the receipt with the raw request and response bodies. When the header "
        "is absent, query receipt_metadata_url for settlement metadata (not "
        "signed proof)."
    )

    return {
        "request_id": request_id,
        "provider_id": provider_id,
        "signed_receipt_header": signed_header,
        "receipt_decoded": receipt_decoded,
        "exchange_receipt": exchange_receipt,
        "receipt_metadata_url": metadata_url,
        "note": note,
    }


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: float,
) -> tuple[int, Any, bytes]:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, method="POST")
    for k, v in headers.items():
        request.add_header(k, v)
    try:
        with _OPENER.open(request, timeout=timeout) as response:
            return response.status, response.headers, response.read(MAX_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, exc.headers, exc.read(MAX_RESPONSE_BYTES + 1)
        finally:
            exc.close()


def check_malibu_available() -> bool:
    """True when MALIBU_API_KEY is configured in the active secret scope."""
    key = _secret(API_KEY_ENV)
    return isinstance(key, str) and bool(key.strip())


def handle_malibu_delegate(args: dict[str, Any] | None = None, **_kwargs: Any) -> str:
    """Execute one non-streaming delegated turn against Malibu."""
    params = args if isinstance(args, dict) else {}
    prompt = params.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return _json({"ok": False, "error": "prompt is required and must be a non-empty string."})

    api_key = (_secret(API_KEY_ENV) or "").strip()
    if not api_key:
        return _json(
            {
                "ok": False,
                "error": (
                    f"{API_KEY_ENV} is not set. Create a key at "
                    "https://malibu.tech/console/keys and add it to Hermes."
                ),
            }
        )

    base_url, base_err = _resolve_base_url(params.get("base_url"))
    if base_err or base_url is None:
        return _json({"ok": False, "error": base_err or "Invalid base_url."})

    model, model_err = _resolve_model(params)
    if model_err or model is None:
        return _json({"ok": False, "error": model_err or "Invalid model."})

    parsed_base = _parse_safe_http_url(base_url)
    host = (parsed_base.hostname or "").lower().rstrip(".") if parsed_base else ""
    if model.lower().endswith("-tee") and not _is_loopback_host(host):
        return _json(
            {
                "ok": False,
                "error": (
                    f"Model '{model}' requires client-sealed RFC 9458 EHBP and "
                    "cannot run over plain HTTPS. Start the local proxy with "
                    "`npx @malibu-ai/sdk proxy` and set "
                    "MALIBU_BASE_URL=http://127.0.0.1:8473/v1."
                ),
            }
        )

    messages: list[dict[str, str]] = []
    system_prompt = params.get("system")
    if isinstance(system_prompt, str) and system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    messages.append({"role": "user", "content": prompt})

    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "max_tokens": _clamp_max_tokens(params.get("max_tokens")),
    }
    temperature = _clamp_temperature(params.get("temperature"))
    if temperature is not None:
        body["temperature"] = temperature

    headers: dict[str, str] = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": f"hermes-malibu-delegate/{__version__}",
    }

    sort_raw = params.get("sort")
    if sort_raw is not None:
        sort_val = str(sort_raw).strip().lower()
        if sort_val not in VALID_SORTS:
            return _json(
                {
                    "ok": False,
                    "error": f"Invalid sort '{sort_val}'. Expected one of: {', '.join(VALID_SORTS)}.",
                }
            )
        headers["X-Malibu-Sort"] = sort_val

    if params.get("free_only") is True:
        headers["X-CE-Free-Only"] = "true"

    endpoint = f"{base_url}/chat/completions"
    try:
        status, resp_headers, raw = _http_post_json(
            endpoint, body, headers, timeout=DEFAULT_TIMEOUT_SECONDS
        )
    except Exception as exc:  # noqa: BLE001 - return clean tool error JSON
        return _json(
            {
                "ok": False,
                "error": f"Request to Malibu failed: {_redact(type(exc).__name__ + ': ' + str(exc), api_key)}",
            }
        )

    if len(raw) > MAX_RESPONSE_BYTES:
        return _json(
            {
                "ok": False,
                "error": f"Response exceeded {MAX_RESPONSE_BYTES} byte limit.",
            }
        )

    if status != 200:
        detail = _redact(raw.decode("utf-8", errors="replace").strip(), api_key)
        return _json(
            {
                "ok": False,
                "status": status,
                "model": model,
                "base_url": base_url,
                "error": detail or f"HTTP {status}",
            }
        )

    try:
        parsed_body = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return _json(
            {
                "ok": False,
                "error": f"Invalid JSON response from Malibu ({type(exc).__name__}).",
            }
        )

    if not isinstance(parsed_body, dict):
        return _json({"ok": False, "error": "Unexpected non-object JSON response from Malibu."})

    content = ""
    finish_reason: str | None = None
    choices = parsed_body.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        msg = choices[0].get("message")
        if isinstance(msg, dict) and isinstance(msg.get("content"), str):
            content = msg["content"]
        fr = choices[0].get("finish_reason")
        if isinstance(fr, str):
            finish_reason = fr

    result: dict[str, Any] = {
        "ok": True,
        "model": parsed_body.get("model") or model,
        "base_url": base_url,
        "content": content,
        "finish_reason": finish_reason,
        "usage": parsed_body.get("usage"),
    }

    if params.get("include_receipt", True) is not False:
        result["receipt"] = _extract_receipt(resp_headers, parsed_body, base_url)

    return _json(result)


def register(ctx: Any) -> None:
    """Hermes Agent standalone plugin entry point."""
    ctx.register_tool(
        name=TOOL_NAME,
        toolset=TOOLSET,
        schema=MALIBU_DELEGATE_SCHEMA,
        handler=handle_malibu_delegate,
        check_fn=check_malibu_available,
    )


__all__ = [
    "register",
    "TOOL_NAME",
    "TOOLSET",
    "PRESET_MODELS",
    "MALIBU_DELEGATE_SCHEMA",
    "handle_malibu_delegate",
    "check_malibu_available",
]
