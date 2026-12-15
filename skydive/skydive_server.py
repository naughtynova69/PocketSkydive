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
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from decision_model import PocketSkydiveEngine
from desktop_backend import HeadlessWebDomBackend, LocalVoicePipelineHook, VisualCanvasFallbackHook

ENGINE = PocketSkydiveEngine()
DESKTOP_BACKEND = HeadlessWebDomBackend(initial_page="dashboard")
VOICE_HOOK = LocalVoicePipelineHook()
VISUAL_HOOK = VisualCanvasFallbackHook()
DESKTOP_ENGINE = PocketSkydiveEngine(backend=DESKTOP_BACKEND, visual_fallback=VISUAL_HOOK)
UI_HTML_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui", "index.html")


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
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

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
            self._send_json(200, st)
            return
        if self.path == "/api/backends":
            self._send_json(200, {
                "active_desktop_backend": DESKTOP_BACKEND.backend_name,
                "page": DESKTOP_BACKEND.page,
                "voice_model": VOICE_HOOK.model_name,
                "visual_fallback_model": VISUAL_HOOK.model_name,
            })
            return
        self._send_json(404, {"error": "not_found"})

    def do_POST(self) -> None:
        req = self._read_json()
        if self.path == "/api/step":
            res = ENGINE.step(str(req.get("goal", "Open Settings")), biometric_approved=bool(req.get("biometric_approved", False)))
            self._send_json(200, {"step": res.__dict__, "state": ENGINE.full_state()})
            return
        if self.path == "/api/desktop_step":
            goal = str(req.get("goal", "Account Settings"))
            res = DESKTOP_ENGINE.step(goal, biometric_approved=bool(req.get("biometric_approved", False)))
            self._send_json(200, {
                "step": res.__dict__,
                "desktop": {"backend": DESKTOP_BACKEND.backend_name, "page": DESKTOP_BACKEND.page, "history": DESKTOP_BACKEND.history[-8:]},
                "state": DESKTOP_ENGINE.full_state(),
            })
            return
        if self.path == "/api/voice_command":
            raw_text = str(req.get("transcript", "Open Settings")).encode("utf-8")
            goal = VOICE_HOOK.transcribe_pcm16(raw_text)
            res = ENGINE.step(goal, biometric_approved=bool(req.get("biometric_approved", False)))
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

        print(f"[PASS] PocketSkydive Server Self-Test: HUD OK, 8-step mission (0 tok, {res['state']['avg_step_ms']} ms/step), firewall BLOCKED attack, desktop_backend & voice_command OK!")
    finally:
        srv.shutdown()
        srv.server_close()


def main() -> None:
    global ENGINE
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--engine-bin", default=None)
    ap.add_argument("--system2-url", default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    ENGINE = PocketSkydiveEngine(engine_bin=args.engine_bin, system2_url=args.system2_url)
    if args.self_test:
        run_self_test()
        return

    srv = HTTPServer((args.host, args.port), SkydiveHandler)
    print(f"PocketSkydive Live HUD listening on http://{args.host}:{args.port}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
