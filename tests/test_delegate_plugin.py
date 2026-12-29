"""Unit tests for the standalone malibu-delegate Hermes Agent tool plugin."""

from __future__ import annotations

import base64
import importlib.util
import json
import os
import sys
import types
import unittest
from pathlib import Path
from typing import Any, Callable
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent


class FakeUnscopedSecretError(RuntimeError):
    """Test double for Hermes's fail-closed UnscopedSecretError."""


def _install_secret_scope(get_secret_fn: Callable[[str], str | None]) -> None:
    agent_mod = types.ModuleType("agent")
    secret_scope_mod = types.ModuleType("agent.secret_scope")
    secret_scope_mod.get_secret = get_secret_fn
    agent_mod.secret_scope = secret_scope_mod
    sys.modules["agent"] = agent_mod
    sys.modules["agent.secret_scope"] = secret_scope_mod


def _load_delegate(get_secret_fn: Callable[[str], str | None] | None = None):
    _install_secret_scope(get_secret_fn or (lambda name: os.environ.get(name)))
    spec = importlib.util.spec_from_file_location(
        "hermes_malibu_delegate_test_mod", ROOT / "delegate" / "__init__.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeContext:
    def __init__(self) -> None:
        self.tools: list[dict[str, Any]] = []

    def register_tool(self, **kwargs: Any) -> None:
        self.tools.append(kwargs)


def _make_receipt_header(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    b64_tuple = base64.b64encode(raw).decode("ascii")
    b64_sig = base64.b64encode(b"fakesig").decode("ascii")
    return f"{b64_tuple}.{b64_sig}"


class MalibuDelegatePluginTests(unittest.TestCase):
    def test_register_matches_manifest_provides_tools(self) -> None:
        mod = _load_delegate()
        ctx = _FakeContext()
        mod.register(ctx)
        self.assertEqual(len(ctx.tools), 1)
        tool = ctx.tools[0]
        self.assertEqual(tool["name"], "malibu_delegate")
        self.assertEqual(tool["toolset"], "malibu")
        self.assertIs(tool["handler"], mod.handle_malibu_delegate)
        self.assertIs(tool["check_fn"], mod.check_malibu_available)
        manifest = (ROOT / "delegate" / "plugin.yaml").read_text(encoding="utf-8")
        self.assertIn("kind: standalone", manifest)
        self.assertIn("- malibu_delegate", manifest)

    def test_check_available_respects_secret_scope_and_propagates_error(self) -> None:
        mod = _load_delegate(lambda name: "mp_test" if name == "MALIBU_API_KEY" else None)
        self.assertTrue(mod.check_malibu_available())

        mod_empty = _load_delegate(lambda _name: None)
        self.assertFalse(mod_empty.check_malibu_available())

        def _boom(_name: str) -> str | None:
            raise FakeUnscopedSecretError("outside scope")

        mod_boom = _load_delegate(_boom)
        with self.assertRaises(FakeUnscopedSecretError):
            mod_boom.check_malibu_available()

    def test_presets_explicit_model_and_env_default(self) -> None:
        secrets = {"MALIBU_API_KEY": "mp_secret"}
        mod = _load_delegate(secrets.get)
        seen: list[dict[str, Any]] = []

        def _fake_post(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float):
            seen.append({"url": url, "payload": payload, "headers": headers, "timeout": timeout})
            body = json.dumps(
                {
                    "model": payload["model"],
                    "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 1},
                }
            ).encode("utf-8")
            return 200, {"X-Request-ID": "req-1"}, body

        with patch.object(mod, "_http_post_json", side_effect=_fake_post):
            for preset, expected_model in (
                ("uncensored", "deepseek/deepseek-v4.1-flash-uncensored"),
                ("low_cost", "deepseek/deepseek-v4.1-flash"),
                ("free", "zai-org/glm-5.3-flash-uncensored"),
            ):
                out = json.loads(mod.handle_malibu_delegate({"prompt": "hi", "preset": preset}))
                self.assertTrue(out["ok"])
                self.assertEqual(seen[-1]["payload"]["model"], expected_model)
                self.assertFalse(seen[-1]["payload"]["stream"])

            secrets["MALIBU_DELEGATE_MODEL"] = "qwen/qwen3.8-27b"
            mod.handle_malibu_delegate({"prompt": "hi"})
            self.assertEqual(seen[-1]["payload"]["model"], "qwen/qwen3.8-27b")

            mod.handle_malibu_delegate({"prompt": "hi", "model": "google/gemini-4-neon"})
            self.assertEqual(seen[-1]["payload"]["model"], "google/gemini-4-neon")

    def test_headers_and_clamping(self) -> None:
        mod = _load_delegate(lambda name: "mp_secret" if name == "MALIBU_API_KEY" else None)
        captured: dict[str, Any] = {}

        def _fake_post(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float):
            captured["url"] = url
            captured["payload"] = payload
            captured["headers"] = headers
            body = json.dumps(
                {"choices": [{"message": {"content": "done"}, "finish_reason": "stop"}]}
            ).encode("utf-8")
            return 200, {}, body

        with patch.object(mod, "_http_post_json", side_effect=_fake_post):
            out = json.loads(
                mod.handle_malibu_delegate(
                    {
                        "prompt": "hello",
                        "system": "be brief",
                        "base_url": "https://exchange.malibu.tech/v1",
                        "sort": "price",
                        "free_only": True,
                        "max_tokens": 999999,
                        "temperature": 5.0,
                        "include_receipt": False,
                    }
                )
            )
        self.assertTrue(out["ok"])
        self.assertNotIn("receipt", out)
        self.assertEqual(captured["url"], "https://exchange.malibu.tech/v1/chat/completions")
        self.assertEqual(captured["headers"]["X-Malibu-Sort"], "price")
        self.assertEqual(captured["headers"]["X-CE-Free-Only"], "true")
        self.assertEqual(captured["payload"]["max_tokens"], 32768)
        self.assertEqual(captured["payload"]["temperature"], 2.0)
        self.assertEqual(captured["payload"]["messages"][0]["role"], "system")

    def test_tee_model_rejected_on_plain_https_and_allowed_on_loopback(self) -> None:
        secrets = {"MALIBU_API_KEY": "mp_secret"}
        mod = _load_delegate(secrets.get)
        out = json.loads(
            mod.handle_malibu_delegate(
                {"prompt": "hi", "model": "deepseek/deepseek-v4.1-flash-uncensored-tee"}
            )
        )
        self.assertFalse(out["ok"])
        self.assertIn("127.0.0.1:8473", out["error"])

        secrets["MALIBU_BASE_URL"] = "http://127.0.0.1:8473/v1"
        body = json.dumps(
            {"choices": [{"message": {"content": "private ok"}, "finish_reason": "stop"}]}
        ).encode("utf-8")
        with patch.object(mod, "_http_post_json", return_value=(200, {}, body)) as mock_post:
            out_local = json.loads(
                mod.handle_malibu_delegate(
                    {"prompt": "hi", "model": "deepseek/deepseek-v4.1-flash-uncensored-tee"}
                )
            )
        self.assertTrue(out_local["ok"])
        self.assertTrue(mock_post.call_args[0][0].startswith("http://127.0.0.1:8473/v1/"))

    def test_inline_receipt_decoding_and_fallbacks(self) -> None:
        mod = _load_delegate(lambda name: "mp_secret" if name == "MALIBU_API_KEY" else None)
        tuple_payload = {
            "model_id": "deepseek/deepseek-v4.1-flash-uncensored",
            "tokens_out": 12,
            "receipt_version": "3",
        }
        receipt_hdr = _make_receipt_header(tuple_payload)
        exchange_rcpt = {"core_sha256": "abc123"}
        resp_body = json.dumps(
            {
                "choices": [{"message": {"content": "answer"}, "finish_reason": "stop"}],
                "exchange_receipt": exchange_rcpt,
            }
        ).encode("utf-8")

        with patch.object(
            mod,
            "_http_post_json",
            return_value=(
                200,
                {
                    "X-Request-ID": "req-42",
                    "X-Provider-Id": "prov-7",
                    "X-MacProvider-Receipt": receipt_hdr,
                },
                resp_body,
            ),
        ):
            out = json.loads(mod.handle_malibu_delegate({"prompt": "hi"}))

        self.assertTrue(out["ok"])
        rcpt = out["receipt"]
        self.assertEqual(rcpt["request_id"], "req-42")
        self.assertEqual(rcpt["provider_id"], "prov-7")
        self.assertEqual(rcpt["signed_receipt_header"], receipt_hdr)
        self.assertEqual(rcpt["receipt_decoded"], tuple_payload)
        self.assertEqual(rcpt["exchange_receipt"], exchange_rcpt)
        self.assertEqual(
            rcpt["receipt_metadata_url"],
            "https://api.malibu.tech/v1/receipts/req-42",
        )

        # Malformed receipt header and missing header both succeed gracefully.
        with patch.object(
            mod,
            "_http_post_json",
            return_value=(
                200,
                {"X-Request-ID": "req-43", "X-MacProvider-Receipt": "not-valid-base64.sig"},
                json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode("utf-8"),
            ),
        ):
            out_bad = json.loads(mod.handle_malibu_delegate({"prompt": "hi"}))
        self.assertTrue(out_bad["ok"])
        self.assertIsNone(out_bad["receipt"]["receipt_decoded"])
        self.assertEqual(
            out_bad["receipt"]["receipt_metadata_url"],
            "https://api.malibu.tech/v1/receipts/req-43",
        )

    def test_ssrf_allowlist_and_error_redaction(self) -> None:
        secret = "mp_super_secret_token_value"
        mod = _load_delegate(lambda name: secret if name == "MALIBU_API_KEY" else None)

        evil = json.loads(
            mod.handle_malibu_delegate(
                {"prompt": "hi", "base_url": "https://evil.example/v1"}
            )
        )
        self.assertFalse(evil["ok"])
        self.assertIn("evil.example", evil["error"])

        http_non_loopback = json.loads(
            mod.handle_malibu_delegate(
                {"prompt": "hi", "base_url": "http://api.malibu.tech/v1"}
            )
        )
        self.assertFalse(http_non_loopback["ok"])

        with patch.object(
            mod,
            "_http_post_json",
            return_value=(401, {}, f"bad key {secret}".encode("utf-8")),
        ):
            err_out = json.loads(mod.handle_malibu_delegate({"prompt": "hi"}))
        self.assertFalse(err_out["ok"])
        self.assertNotIn(secret, err_out["error"])
        self.assertIn("[REDACTED]", err_out["error"])


if __name__ == "__main__":
    unittest.main()
