"""Unit tests for the Malibu Hermes model-provider plugin."""

from __future__ import annotations

import importlib.util
import os
import sys
import types
import unittest
from dataclasses import dataclass, field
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


def _load_plugin(get_secret_fn: Callable[[str], str | None] | None = None):
    registered: list[Any] = []

    providers_mod = types.ModuleType("providers")
    providers_mod.register_provider = registered.append

    providers_base_mod = types.ModuleType("providers.base")

    @dataclass
    class ProviderProfile:
        name: str
        api_mode: str = "chat_completions"
        aliases: tuple = ()
        display_name: str = ""
        description: str = ""
        signup_url: str = ""
        env_vars: tuple = ()
        base_url: str = ""
        models_url: str = ""
        auth_type: str = "api_key"
        supports_vision: bool = False
        fallback_models: tuple = ()
        hostname: str = ""
        hostnames: tuple = ()
        models_dev_id: str = ""
        default_max_tokens: int | None = None
        default_aux_model: str = ""
        model_capabilities: dict[str, dict[str, Any]] = field(default_factory=dict)
        aggregator: bool = False
        catalog_aliases: bool = False
        auth_handler: Any = None

    providers_base_mod.ProviderProfile = ProviderProfile

    sys.modules["providers"] = providers_mod
    sys.modules["providers.base"] = providers_base_mod
    _install_secret_scope(get_secret_fn or (lambda name: os.environ.get(name)))

    spec = importlib.util.spec_from_file_location(
        "hermes_malibu_test_mod", ROOT / "__init__.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, registered


class MalibuPluginTests(unittest.TestCase):
    def test_registers_malibu_profile(self) -> None:
        mod, registered = _load_plugin()
        self.assertEqual(len(registered), 1)
        profile = registered[0]
        self.assertEqual(profile.name, "malibu")
        self.assertEqual(profile.base_url, "https://api.malibu.tech/v1")
        self.assertEqual(profile.env_vars, ("MALIBU_API_KEY", "MALIBU_BASE_URL"))
        self.assertIn("zai-org/glm-5.3-flash-uncensored", profile.fallback_models)
        self.assertIn("deepseek/deepseek-v4.1-flash", profile.fallback_models)
        self.assertIn("google/gemini-4-neon", profile.fallback_models)
        self.assertEqual(
            profile.get_model_context_length("deepseek/deepseek-v4.1-flash"), 1_048_576
        )
        self.assertEqual(profile.get_max_tokens("google/gemini-4-neon"), 65_536)
        mod._CATALOG.invalidate()

    def test_snapshot_filters_and_orders_models(self) -> None:
        mod, _ = _load_plugin()
        entries = [
            {
                "id": "unavailable/model",
                "available": False,
                "capabilities": {"context_length": 128000, "tools": True},
            },
            {
                "id": "no-tools/model",
                "available": True,
                "capabilities": {"context_length": 128000, "tools": False},
            },
            {
                "id": "google/gemini-4-neon",
                "available": True,
                "capabilities": {
                    "context_length": 1_000_000,
                    "max_output_tokens": 65_536,
                    "reasoning": True,
                    "supported_reasoning_efforts": ["low", "medium", "high"],
                    "tools": True,
                },
            },
            {
                "id": "Solstice-AI/GLM-5.3-Flash-UNCENSORED-mlx-oQ4e-DFlash2",
                "aliases": ["zai-org/glm-5.3-flash-uncensored"],
                "available": True,
                "capabilities": {
                    "context_length": 200_000,
                    "max_output_tokens": 65_536,
                    "reasoning": True,
                    "supported_reasoning_efforts": ["none", "low", "medium", "high", "max"],
                    "tools": True,
                },
            },
        ]
        with patch.object(mod, "_fetch_catalog_entries", return_value=entries):
            models = mod.malibu.fetch_models(api_key="mp_test")
        self.assertEqual(
            models,
            ["zai-org/glm-5.3-flash-uncensored", "google/gemini-4-neon"],
        )
        self.assertEqual(
            mod.malibu.get_model_context_length("zai-org/glm-5.3-flash-uncensored"),
            200_000,
        )
        self.assertEqual(
            mod.malibu.supported_reasoning_efforts("zai-org/glm-5.3-flash-uncensored"),
            ("none", "low", "medium", "high", "max"),
        )

    def test_ehbp_tee_models_filtered_on_plain_https_and_kept_on_loopback(self) -> None:
        mod, registered = _load_plugin()
        profile = registered[0]
        self.assertFalse(any(m.lower().endswith("-tee") for m in mod.FALLBACK_MODELS))
        self.assertFalse(any(m.lower().endswith("-tee") for m in profile.fallback_models))

        entries = [
            {
                "id": "zai-org/glm-5.3-flash-uncensored",
                "available": True,
                "capabilities": {"context_length": 200_000, "tools": True},
            },
            {
                "id": "deepseek/deepseek-v4.1-flash-uncensored",
                "available": True,
                "capabilities": {"context_length": 1_048_576, "tools": True},
            },
            {
                "id": "deepseek/deepseek-v4.1-flash-uncensored-tee",
                "available": True,
                "capabilities": {"context_length": 1_048_576, "tools": True},
            },
            {
                "id": "vendor/model-ehbp-flag",
                "available": True,
                "capabilities": {"context_length": 128_000, "tools": True, "ehbp": True},
            },
            {
                "id": "vendor/model-ehbp-required",
                "available": True,
                "capabilities": {
                    "context_length": 128_000,
                    "tools": True,
                    "ehbp_required": True,
                },
            },
        ]

        mod._CATALOG.invalidate()
        with patch.object(mod, "_fetch_catalog_entries", return_value=entries):
            https_models = mod.malibu.fetch_models(
                api_key="mp_test", base_url="https://api.malibu.tech/v1"
            )
            loopback_models = mod.malibu.fetch_models(
                api_key="mp_test", base_url="http://127.0.0.1:8473/v1"
            )

        self.assertEqual(
            https_models,
            [
                "zai-org/glm-5.3-flash-uncensored",
                "deepseek/deepseek-v4.1-flash-uncensored",
            ],
        )
        self.assertEqual(
            loopback_models,
            [
                "zai-org/glm-5.3-flash-uncensored",
                "deepseek/deepseek-v4.1-flash-uncensored",
                "deepseek/deepseek-v4.1-flash-uncensored-tee",
                "vendor/model-ehbp-flag",
                "vendor/model-ehbp-required",
            ],
        )
        mod._CATALOG.invalidate()

    def test_is_loopback_base_url(self) -> None:
        mod, _ = _load_plugin()
        for url in (
            "http://127.0.0.1:8473/v1",
            "http://localhost:8473/v1",
            "http://[::1]:8473/v1",
            "https://127.0.0.1:8473/v1",
            "https://localhost:8473/v1",
            "https://[::1]:8473/v1",
        ):
            with self.subTest(url=url):
                self.assertTrue(mod._is_loopback_base_url(url))
        for url in (
            "https://api.malibu.tech/v1",
            "https://127.0.0.1.evil.example/v1",
            "ftp://127.0.0.1:8473/v1",
            "http://user:pass@127.0.0.1:8473/v1",
            "http://[::1:8473/v1",
        ):
            with self.subTest(url=url):
                self.assertFalse(mod._is_loopback_base_url(url))

    def test_auth_transport_security_guards(self) -> None:
        mod, _ = _load_plugin()
        self.assertTrue(mod._can_send_auth("https://api.malibu.tech/v1/models"))
        self.assertTrue(mod._can_send_auth("http://localhost:8080/v1/models"))
        self.assertTrue(mod._can_send_auth("http://127.0.0.1:8080/v1/models"))
        self.assertFalse(mod._can_send_auth("http://api.malibu.tech/v1/models"))
        self.assertIsNone(
            mod._NoRedirect().redirect_request(None, None, 302, "", {}, "https://evil.example")
        )

    def test_reasoning_effort_clamping(self) -> None:
        mod, _ = _load_plugin()
        extra_body, top = mod.malibu.build_api_kwargs_extras(
            reasoning_config={"effort": "max"},
            model="deepseek/deepseek-v4.1-flash",
        )
        self.assertEqual(extra_body, {})
        self.assertEqual(top, {"reasoning_effort": "high"})

        extra_body2, top2 = mod.malibu.build_api_kwargs_extras(
            reasoning_config={"effort": "none"},
            model="zai-org/glm-5.3-flash-uncensored",
        )
        self.assertEqual(extra_body2, {})
        self.assertEqual(top2, {"reasoning_effort": "none"})

    def test_secret_single_profile_reads_via_secret_scope(self) -> None:
        mod, _ = _load_plugin(lambda name: os.environ.get(name))
        with patch.dict(
            os.environ,
            {
                "MALIBU_API_KEY": "mp_single_profile_key",
                "MALIBU_BASE_URL": "https://custom.malibu.example/v1",
            },
            clear=False,
        ):
            self.assertEqual(mod._secret("MALIBU_API_KEY"), "mp_single_profile_key")
            self.assertEqual(
                mod._secret("MALIBU_BASE_URL"), "https://custom.malibu.example/v1"
            )
            with patch.object(mod, "_fetch_catalog_entries", return_value=[]) as fetch:
                mod.malibu.fetch_models()
            fetch.assert_called_once_with(
                "https://custom.malibu.example/v1", "mp_single_profile_key", 8.0
            )

    def test_secret_keyless_routed_profile_does_not_leak_launch_env(self) -> None:
        # In a multiplexed gateway, a keyless routed profile's secret scope
        # intentionally returns None even when the launch profile has env vars.
        mod, _ = _load_plugin(lambda _name: None)
        with patch.dict(
            os.environ,
            {
                "MALIBU_API_KEY": "mp_launch_profile_secret",
                "MALIBU_BASE_URL": "https://launch-profile.example/v1",
            },
            clear=False,
        ):
            self.assertIsNone(mod._secret("MALIBU_API_KEY"))
            self.assertIsNone(mod._secret("MALIBU_BASE_URL"))
            with patch.object(mod, "_fetch_catalog_entries", return_value=[]) as fetch:
                mod.malibu.fetch_models()
            fetch.assert_called_once_with("https://api.malibu.tech/v1", None, 8.0)

            with patch.object(mod._CATALOG, "_warm") as warm:
                mod._CATALOG.current_snapshot(mod.malibu.base_url)
            warm.assert_called_once_with("https://api.malibu.tech/v1", None)

    def test_secret_propagates_fail_closed_error(self) -> None:
        def fail_closed(name: str) -> str | None:
            raise FakeUnscopedSecretError(f"no secret scope active for {name}")

        mod, _ = _load_plugin(fail_closed)
        with patch.dict(
            os.environ,
            {
                "MALIBU_API_KEY": "mp_launch_profile_secret",
                "MALIBU_BASE_URL": "https://launch-profile.example/v1",
            },
            clear=False,
        ):
            with self.assertRaises(FakeUnscopedSecretError):
                mod._secret("MALIBU_API_KEY")
            with self.assertRaises(FakeUnscopedSecretError):
                mod.malibu.fetch_models()
            with self.assertRaises(FakeUnscopedSecretError):
                mod._CATALOG.current_snapshot(mod.malibu.base_url)


if __name__ == "__main__":
    unittest.main()
