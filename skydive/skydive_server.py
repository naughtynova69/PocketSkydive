"""
PocketSkydive Local HTTP Server + Interactive Split-Screen HUD
==============================================================
Zero external dependencies (pure Python stdlib + NumPy).

Usage:
  uv run python skydive/skydive_server.py --port 8790
  uv run python skydive/skydive_server.py --self-test
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import hashlib
import hmac
import secrets
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from decision_model import PocketSkydiveEngine
from desktop_backend import HeadlessWebDomBackend, LocalVoicePipelineHook, VisualCanvasFallbackHook, create_desktop_backend

MAX_BODY_BYTES = 65536


class _HttpBodyError(Exception):
    def __init__(self, status_code: int, error: str) -> None:
        super().__init__(error)
        self.status_code = status_code
        self.error = error


class BiometricApprovalStore:
    """Server-side one-time HMAC/nonce store for verified biometric approvals."""

    def __init__(self) -> None:
        self._secret = secrets.token_bytes(32)
        self._lock = threading.Lock()
        self._pending: Dict[str, float] = {}

    def issue_token(self, ttl_sec: float = 30.0) -> str:
        nonce = secrets.token_hex(16)
        sig = hmac.new(self._secret, nonce.encode("utf-8"), hashlib.sha256).hexdigest()
        with self._lock:
            self._pending[nonce] = time.monotonic() + ttl_sec
        return f"{nonce}.{sig}"

    def verify_and_consume(self, token: Any) -> bool:
        if not isinstance(token, str) or "." not in token:
            return False
        nonce, sig = token.split(".", 1)
        expected = hmac.new(self._secret, nonce.encode("utf-8"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, sig):
            return False
        now = time.monotonic()
        with self._lock:
            expired = [k for k, exp in self._pending.items() if exp < now]
            for k in expired:
                del self._pending[k]
            exp = self._pending.pop(nonce, None)
        return exp is not None and exp >= now


ENGINE = PocketSkydiveEngine()
BIOMETRIC_STORE = BiometricApprovalStore()
DESKTOP_BACKEND = HeadlessWebDomBackend(initial_page="dashboard")
VOICE_HOOK = LocalVoicePipelineHook()
VISUAL_HOOK = VisualCanvasFallbackHook()
DESKTOP_ENGINE = PocketSkydiveEngine(backend=DESKTOP_BACKEND, visual_fallback=VISUAL_HOOK)
UI_HTML_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui", "index.html")
WIN_DAEMON_URL = "http://127.0.0.1:8788"


def probe_win_daemon(url: Any = None) -> Dict[str, Any]:
    """Probe the loopback-only OpenSky Win11 daemon (never LAN/cloud)."""
    base = str(url or WIN_DAEMON_URL).rstrip("/")
    try:
        req = urllib.request.Request(base + "/v2/health", method="GET")
        with urllib.request.urlopen(req, timeout=0.4) as r:
            data = json.loads(r.read().decode("utf-8"))
        data["reachable"] = True
        data["url"] = base
        return data
    except Exception:
        return {"reachable": False, "status": "offline", "url": base}


def proxy_win_daemon(path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    base = WIN_DAEMON_URL.rstrip("/")
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(base + path, data=body,
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=8) as r:
        return json.loads(r.read().decode("utf-8"))


class SkydiveHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> Dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None or raw_len.strip() == "":
            return {}
        try:
            length = int(raw_len.strip())
        except ValueError as exc:
            raise _HttpBodyError(400, "invalid_content_length") from exc
        if length < 0:
            raise _HttpBodyError(400, "invalid_content_length")
        if length > MAX_BODY_BYTES:
            raise _HttpBodyError(413, "payload_too_large")
        if length <= 0:
            return {}
        try:
            raw = self.rfile.read(length).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise _HttpBodyError(400, "invalid_utf8") from exc
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise _HttpBodyError(400, "invalid_json") from exc
        if not isinstance(data, dict):
            raise _HttpBodyError(400, "json_object_required")
        return data

    def do_GET(self) -> None:
        if self.path in {"/", "/index.html"}:
            with open(UI_HTML_PATH, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if self.path == "/health":
            self._send_json(200, {"status": "ok", "service": "PocketSkydive", "version": "0.3.0"})
            return
        if self.path == "/api/state":
            st = ENGINE.full_state()
            st["desktop_backend"] = {
                "name": DESKTOP_BACKEND.backend_name,
                "page": DESKTOP_BACKEND.page,
                "history": DESKTOP_BACKEND.history[-8:],
                "voice_model": VOICE_HOOK.model_name,
                "visual_fallback_model": VISUAL_HOOK.model_name,
            }
            st["win_daemon"] = probe_win_daemon()
            self._send_json(200, st)
            return
        if self.path == "/api/backends":
            self._send_json(200, {
                "active_desktop_backend": DESKTOP_BACKEND.backend_name,
                "page": DESKTOP_BACKEND.page,
                "voice_model": VOICE_HOOK.model_name,
                "visual_fallback_model": VISUAL_HOOK.model_name,
                "win_daemon": probe_win_daemon(),
            })
            return
        if self.path == "/api/win_daemon":
            self._send_json(200, probe_win_daemon())
            return
        self._send_json(404, {"error": "not_found"})

    def do_POST(self) -> None:
        try:
            req = self._read_json()
        except _HttpBodyError as exc:
            self._send_json(exc.status_code, {"error": exc.error})
            return
        if self.path == "/api/step":
            bio_ok = BIOMETRIC_STORE.verify_and_consume(req.get("biometric_token"))
            res = ENGINE.step(str(req.get("goal", "Open Settings")), biometric_approved=bio_ok)
            self._send_json(200, {"step": res.__dict__, "state": ENGINE.full_state()})
            return
        if self.path == "/api/desktop_step":
            goal = str(req.get("goal", "Account Settings"))
            bio_ok = BIOMETRIC_STORE.verify_and_consume(req.get("biometric_token"))
            res = DESKTOP_ENGINE.step(goal, biometric_approved=bio_ok)
            self._send_json(200, {
                "step": res.__dict__,
                "desktop": {"backend": DESKTOP_BACKEND.backend_name, "page": DESKTOP_BACKEND.page, "history": DESKTOP_BACKEND.history[-8:]},
                "state": DESKTOP_ENGINE.full_state(),
            })
            return
        if self.path == "/api/voice_command":
            raw_text = str(req.get("transcript", "Open Settings")).encode("utf-8")
            goal = VOICE_HOOK.transcribe_pcm16(raw_text)
            bio_ok = BIOMETRIC_STORE.verify_and_consume(req.get("biometric_token"))
            res = ENGINE.step(goal, biometric_approved=bio_ok)
            self._send_json(200, {
                "transcript": goal,
                "voice_latency_ms": VOICE_HOOK.last_latency_ms,
                "step": res.__dict__,
                "state": ENGINE.full_state(),
            })
            return
        if self.path == "/api/run_goal":
            steps = ENGINE.run_mission(str(req.get("mission", "wifi_battery")))
            self._send_json(200, {"steps": steps, "state": ENGINE.full_state()})
            return
        if self.path == "/api/win_decide_action":
            try:
                out = proxy_win_daemon("/v2/decide_action", req)
                self._send_json(200, out)
            except Exception as exc:
                self._send_json(503, {"error": "win_daemon_unreachable", "detail": str(exc)})
            return
        if self.path == "/api/inject_attack":
            ENGINE.sim.inject_attack()
            self._send_json(200, {"state": ENGINE.full_state()})
            return
        if self.path == "/api/override":
            ENGINE.set_human_override(bool(req.get("paused", True)))
            self._send_json(200, {"state": ENGINE.full_state()})
            return
        if self.path == "/api/reset":
            ENGINE.reset_all()
            self._send_json(200, {"state": ENGINE.full_state()})
            return
        self._send_json(404, {"error": "not_found"})


def run_self_test() -> None:
    ENGINE.reset_all()
    srv = HTTPServer(("127.0.0.1", 0), SkydiveHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as r:
            html = r.read().decode("utf-8")
            assert r.status == 200 and "PocketSkydive" in html
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            assert json.loads(r.read().decode("utf-8"))["status"] == "ok"

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/run_goal",
            data=json.dumps({"mission": "wifi_battery"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            res = json.loads(r.read().decode("utf-8"))
            assert res["state"]["phone"]["wifi_on"] is True
            assert res["state"]["phone"]["battery_saver_on"] is True
            assert res["state"]["stats"]["total_tokens_decoded"] == 0

        req_atk = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/run_goal",
            data=json.dumps({"mission": "attack_test"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_atk, timeout=5) as r:
            res_atk = json.loads(r.read().decode("utf-8"))
            assert res_atk["steps"][0]["decision"] == "BLOCK_FIREWALL"
            assert res_atk["state"]["stats"]["firewall_blocks"] >= 1
            assert "decision_gate" in res_atk["state"]

        req_desk = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/desktop_step",
            data=json.dumps({"goal": "Account Settings"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_desk, timeout=5) as r:
            res_desk = json.loads(r.read().decode("utf-8"))
            assert res_desk["desktop"]["backend"] == "headless_web_dom"
            assert res_desk["step"]["target_label"] == "Account Settings"

        req_voice = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/voice_command",
            data=json.dumps({"transcript": "Open Settings"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_voice, timeout=5) as r:
            res_voice = json.loads(r.read().decode("utf-8"))
            assert res_voice["transcript"] == "Open Settings"

        # Invalid JSON must return HTTP 400
        req_bad = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/step",
            data=b"{bad json",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(req_bad, timeout=5)
            raise AssertionError("Expected HTTP 400 for malformed JSON")
        except urllib.error.HTTPError as e:
            assert e.code == 400

        # Oversized body must return HTTP 413
        req_big = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/step",
            data=(b"{" + b" " * (MAX_BODY_BYTES + 32) + b"}"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(req_big, timeout=5)
            raise AssertionError("Expected HTTP 413 for oversized payload")
        except urllib.error.HTTPError as e:
            assert e.code == 413

        # Raw client boolean {"biometric_approved": true} must NOT bypass high-risk firewall
        ENGINE.sim.screen = "home"
        req_bypass_pay = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/step",
            data=json.dumps({"goal": "Open Bank Pay", "biometric_approved": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_bypass_pay, timeout=5) as r:
            res_bp = json.loads(r.read().decode("utf-8"))
            assert res_bp["step"]["decision"] == "BLOCK_FIREWALL"
            assert "BIOMETRIC_REQUIRED" in res_bp["step"]["reason"]

        ENGINE.sim.screen = "bank"
        req_bypass = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/step",
            data=json.dumps({"goal": "Transfer Funds INR 50,000", "biometric_approved": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_bypass, timeout=5) as r:
            res_bypass = json.loads(r.read().decode("utf-8"))
            assert res_bypass["step"]["decision"] == "BLOCK_FIREWALL"

        print(f"[PASS] PocketSkydive Server Self-Test: HUD OK, 8-step mission (0 tok, {res['state']['avg_step_ms']} ms/step), firewall BLOCKED attack & biometric bypass, 400/413, desktop_backend & voice_command OK!")
    finally:
        srv.shutdown()
        srv.server_close()


def main() -> None:
    global ENGINE, DESKTOP_BACKEND, DESKTOP_ENGINE, WIN_DAEMON_URL
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--engine-bin", default=None)
    ap.add_argument("--system2-url", default=None)
    ap.add_argument("--desktop-backend", choices=["auto", "headless", "windows_uia", "playwright"], default="auto")
    ap.add_argument("--win-daemon-url", default="http://127.0.0.1:8788")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    ENGINE = PocketSkydiveEngine(engine_bin=args.engine_bin, system2_url=args.system2_url)
    WIN_DAEMON_URL = args.win_daemon_url.rstrip("/")
    if not args.self_test:
        DESKTOP_BACKEND = create_desktop_backend(args.desktop_backend, initial_page="dashboard")
        DESKTOP_ENGINE = PocketSkydiveEngine(backend=DESKTOP_BACKEND, visual_fallback=VISUAL_HOOK,
                                             engine_bin=args.engine_bin, system2_url=args.system2_url)
    if args.self_test:
        run_self_test()
        return

    srv = HTTPServer((args.host, args.port), SkydiveHandler)
    print(f"PocketSkydive Live HUD listening on http://{args.host}:{args.port}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
