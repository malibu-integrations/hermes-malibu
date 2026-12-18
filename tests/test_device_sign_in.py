"""Tests for ``hermes auth add malibu`` browser sign-in (RFC 8628 device flow)."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import threading
import types
import unittest
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from test_malibu_plugin import _load_plugin

KEY = "mp_device_test_key_0123456789"


class FakeGateway:
    """Loopback stand-in for the gateway's /v1/auth/device/* routes."""

    def __init__(self) -> None:
        self.start_status = 200
        self.start_body: dict[str, Any] = {}
        self.poll_script: list[tuple[int, dict[str, Any], dict[str, str]]] = []
        self.requests: list[tuple[str, dict[str, Any]]] = []
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:  # quiet
                pass

            def do_POST(self) -> None:  # noqa: N802
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                gateway.requests.append((self.path, json.loads(raw or b"{}")))
                if self.path == "/v1/auth/device/start":
                    status, body, headers = gateway.start_status, gateway.start(), {}
                elif self.path == "/v1/auth/device/poll":
                    status, body, headers = gateway.poll_script.pop(0)
                else:
                    status, body, headers = 404, {"error": {"code": "not_found"}}, {}
                data = json.dumps(body).encode()
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def start(self) -> dict[str, Any]:
        body = {
            "device_code": "mdc_test",
            "user_code": "BCDF-GHJK",
            "verification_uri": "https://malibu.tech/console/connect",
            "verification_uri_complete": "https://malibu.tech/console/connect?code=BCDF-GHJK",
            "expires_in": 600,
            "interval": 5,
        }
        body.update(self.start_body)
        return body

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@dataclass
class FakeCredential:
    provider: str
    id: str
    label: str
    auth_type: str
    priority: int
    source: str
    access_token: str
    base_url: str | None = None


class FakePool:
    def __init__(self) -> None:
        self.entries: list[FakeCredential] = []

    def add_entry(self, entry: FakeCredential) -> FakeCredential:
        self.entries.append(entry)
        return entry


def _install_pool() -> FakePool:
    pool = FakePool()
    mod = types.ModuleType("agent.credential_pool")
    mod.AUTH_TYPE_API_KEY = "api_key"
    mod.PooledCredential = FakeCredential
    mod.load_pool = lambda provider: pool
    sys.modules["agent.credential_pool"] = mod
    return pool


def _args(**kw: Any) -> SimpleNamespace:
    base = dict(provider="malibu", api_key=None, auth_type=None, label=None,
                no_browser=True, timeout=5.0, priority=None)
    base.update(kw)
    return SimpleNamespace(**base)


class DeviceSignInTests(unittest.TestCase):
    def setUp(self) -> None:
        self.gw = FakeGateway()
        self.mod, self.registered = _load_plugin(
            lambda name: self.gw.base if name == "MALIBU_BASE_URL" else None
        )
        self.pool = _install_pool()
        self.addCleanup(self.gw.close)
        self.addCleanup(lambda: sys.modules.pop("agent.credential_pool", None))
        sleep = patch.object(self.mod.time, "sleep", lambda s: self.sleeps.append(s))
        self.sleeps: list[float] = []
        sleep.start()
        self.addCleanup(sleep.stop)

    def run_add(self, args: SimpleNamespace) -> tuple[Any, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            try:
                result = self.mod.auth_handler("add", args)
            except SystemExit as exc:
                result = exc
        return result, out.getvalue()

    def test_profile_carries_auth_handler(self) -> None:
        self.assertIs(self.registered[0].auth_handler, self.mod.auth_handler)

    def test_approved_sign_in_saves_key_once_and_never_prints_it(self) -> None:
        self.gw.poll_script = [
            (400, {"error": "authorization_pending", "interval": 5}, {}),
            (400, {"error": "slow_down", "interval": 10}, {}),
            (200, {"access_token": KEY, "api_key": KEY, "token_type": "Bearer",
                   "key_id": "k1", "key_prefix": "abcd", "client_name": "hermes-agent"}, {}),
        ]
        result, out = self.run_add(_args())
        self.assertIs(result, True)
        self.assertEqual(len(self.pool.entries), 1)
        entry = self.pool.entries[0]
        self.assertEqual((entry.provider, entry.auth_type, entry.source, entry.access_token),
                         ("malibu", "api_key", "manual:malibu_device", KEY))
        self.assertEqual(entry.label, "hermes-agent")
        self.assertEqual(entry.base_url, self.gw.base)
        self.assertNotIn(KEY, out)
        self.assertIn("BCDF-GHJK", out)
        self.assertIn("https://malibu.tech/console/connect?code=BCDF-GHJK", out)
        self.assertEqual(self.sleeps, [5, 5, 10], "slow_down adds 5 seconds")
        start = self.gw.requests[0]
        self.assertEqual(start, ("/v1/auth/device/start", {"client_name": "hermes-agent"}))
        self.assertEqual(self.gw.requests[1][1]["grant_type"],
                         "urn:ietf:params:oauth:grant-type:device_code")

    def test_label_becomes_client_name(self) -> None:
        self.gw.poll_script = [(200, {"api_key": KEY}, {})]
        result, _ = self.run_add(_args(label="Work Laptop!"))
        self.assertIs(result, True)
        self.assertEqual(self.gw.requests[0][1], {"client_name": "work-laptop"})
        self.assertEqual(self.pool.entries[0].label, "Work Laptop!")

    def test_denied_and_expired_save_nothing(self) -> None:
        for code, words in (("access_denied", "denied"), ("expired_token", "expired"),
                            ("invalid_grant", "expired")):
            with self.subTest(code=code):
                self.gw.requests.clear()
                self.gw.poll_script = [(400, {"error": code}, {})]
                result, _ = self.run_add(_args())
                self.assertIsInstance(result, SystemExit)
                self.assertIn(words, str(result.code))
        self.assertEqual(self.pool.entries, [])

    def test_redirect_is_not_followed(self) -> None:
        self.gw.poll_script = [(302, {}, {"Location": "https://example.invalid/steal"})]
        result, _ = self.run_add(_args())
        self.assertIsInstance(result, SystemExit)
        self.assertIn("HTTP 302", str(result.code))
        self.assertEqual(self.pool.entries, [])

    def test_feature_off_points_to_paste_flow(self) -> None:
        self.gw.start_status = 404
        result, _ = self.run_add(_args())
        self.assertIsInstance(result, SystemExit)
        self.assertIn("--type api-key", str(result.code))

    def test_unsafe_or_garbled_server_text_is_refused(self) -> None:
        for override in ({"verification_uri_complete": "javascript:alert(1)", "verification_uri": "file:///etc/passwd"},
                         {"verification_uri_complete": "http://evil.example/connect", "verification_uri": ""}):
            with self.subTest(override=override):
                self.gw.start_body = override
                result, _ = self.run_add(_args())
                self.assertIsInstance(result, SystemExit)
                self.assertIn("Could not start", str(result.code))
        self.gw.start_body = {"user_code": "BCDF-\x1b[31mGHJK"}
        self.gw.poll_script = [(200, {"api_key": KEY}, {})]
        result, out = self.run_add(_args())
        self.assertIs(result, True)
        self.assertNotIn("\x1b", out)

    def test_paste_flow_and_other_actions_stay_built_in(self) -> None:
        for action, args in (("add", _args(api_key="mp_pasted")), ("add", _args(auth_type="api-key")),
                             ("add", _args(auth_type="api_key")), ("status", _args()),
                             ("logout", _args()), ("refresh", _args())):
            with self.subTest(action=action, args=args):
                self.assertIs(self.mod.auth_handler(action, args), False)
        self.assertEqual(self.gw.requests, [])

    def test_older_hermes_without_pool_falls_back(self) -> None:
        sys.modules.pop("agent.credential_pool", None)
        with patch.dict(sys.modules, {"agent.credential_pool": None}):
            self.assertIs(self.mod.auth_handler("add", _args()), False)
        self.assertEqual(self.gw.requests, [])

    def test_ctrl_c_exits_130_and_saves_nothing(self) -> None:
        def interrupt(_s: float) -> None:
            raise KeyboardInterrupt

        with patch.object(self.mod.time, "sleep", interrupt):
            result, out = self.run_add(_args())
        self.assertIsInstance(result, SystemExit)
        self.assertEqual(result.code, 130)
        self.assertIn("Nothing was saved", out)
        self.assertEqual(self.pool.entries, [])

    def test_lasting_network_failure_stops_and_saves_nothing(self) -> None:
        calls = {"n": 0}
        real_post = self.mod._device_post

        def flaky(url: str, payload: dict[str, str], timeout: float):
            if url.endswith("/start"):
                return real_post(url, payload, timeout)
            calls["n"] += 1
            raise OSError("certificate verify failed")

        with patch.object(self.mod, "_device_post", flaky):
            result, _ = self.run_add(_args())
        self.assertIsInstance(result, SystemExit)
        self.assertIn("Lost contact", str(result.code))
        self.assertEqual(calls["n"], self.mod.DEVICE_MAX_POLL_FAILURES)
        self.assertEqual(self.pool.entries, [])

    def test_bad_timeout_is_refused(self) -> None:
        result, _ = self.run_add(_args(timeout=-1))
        self.assertIsInstance(result, SystemExit)
        self.assertIn("--timeout", str(result.code))
        self.assertEqual(self.gw.requests, [])

    def test_plain_http_remote_base_is_refused(self) -> None:
        mod, _ = _load_plugin(lambda name: "http://api.example.com/v1" if name == "MALIBU_BASE_URL" else None)
        _install_pool()
        with self.assertRaises(SystemExit) as ctx:
            mod.auth_handler("add", _args())
        self.assertIn("https", str(ctx.exception.code))

    def test_client_name_rules(self) -> None:
        f = self.mod._device_client_name
        self.assertEqual(f(None), "hermes-agent")
        self.assertEqual(f("  "), "hermes-agent")
        self.assertEqual(f("-Dev Box_2"), "dev-box_2")
        self.assertEqual(f("é" * 3), "hermes-agent")
        self.assertEqual(len(f("a" * 100)), 64)


if __name__ == "__main__":
    unittest.main()
