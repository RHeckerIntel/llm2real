"""HTTP server exposing the harness. Runs on the robot PC (or anywhere with --sim).

Endpoints (JSON):
  GET  /health          -> {"ok": true, "backend": ...}
  GET  /tools           -> tool schemas
  POST /call            {"name": ..., "args": {...}} -> Result JSON
  POST /stop            abort the current motion immediately (not queued behind it)

Bind to localhost and reach it through an SSH tunnel:
  ssh -N -L 8765:localhost:8765 user@robot-pc
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from llm2real.backends import make_backend
from llm2real.config import load_config, load_profile
from llm2real.harness import Harness
from llm2real.tools import TOOLS, LocalExecutor


def _terminal_confirm(what: str) -> bool:
    answer = input(f"\n[confirm] {what}? [y/N] ").strip().lower()
    return answer in ("y", "yes")


def build_harness(cfg: dict, confirm: bool = False) -> Harness:
    try:
        profile = load_profile(cfg["assets"])
    except FileNotFoundError as error:
        print(f"warning: {error}; running without poses/workspace from the dataset", file=sys.stderr)
        profile = None
    backend = make_backend(cfg, profile)
    return Harness(backend, profile, cfg, confirm=_terminal_confirm if confirm else None)


def make_server(harness: Harness, host: str, port: int, token: str | None) -> ThreadingHTTPServer:
    executor = LocalExecutor(harness)

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, code: int, payload: dict | list) -> None:
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self) -> bool:
            if token and self.headers.get("X-Token") != token:
                self._reply(401, {"error": "bad or missing X-Token"})
                return False
            return True

        def do_GET(self) -> None:  # noqa: N802
            if not self._authorized():
                return
            if self.path == "/health":
                self._reply(200, {"ok": True, "backend": harness.cfg["robot"]["backend"],
                                  "cameras": harness.backend.camera_names})
            elif self.path == "/tools":
                self._reply(200, TOOLS)
            else:
                self._reply(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._authorized():
                return
            if self.path == "/stop":
                self._reply(200, harness.stop().to_json())
                return
            if self.path != "/call":
                self._reply(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length) or b"{}")
                name, args = req["name"], req.get("args") or {}
            except (ValueError, KeyError) as error:
                self._reply(400, {"error": f"bad request: {error}"})
                return
            print(f"-> {name} {json.dumps(args)}", flush=True)
            result = executor.call(name, args)
            print(("!! " if result.is_error else "<- ") + result.text.splitlines()[0], flush=True)
            self._reply(200, result.to_json())

        def log_message(self, fmt: str, *args) -> None:  # quieter default logging
            pass

    return ThreadingHTTPServer((host, port), Handler)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run the llm2real robot harness server.")
    ap.add_argument("--config", help="YAML config (see configs/robot.example.yaml)")
    ap.add_argument("--sim", action="store_true", help="use the simulator backend (no hardware)")
    ap.add_argument("--confirm", action="store_true", help="ask in this terminal before every motion")
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    ap.add_argument("--start-pose", metavar="NAME",
                    help="after connecting, move both arms slowly to this named pose (e.g. 'start')")
    ap.add_argument("--start-speed", type=float, default=0.3, help="speed fraction for --start-pose")
    args = ap.parse_args(argv)

    overrides: dict = {}
    if args.sim:
        overrides["robot"] = {"backend": "sim"}
    if args.confirm:
        overrides["safety"] = {"confirm_motions": True}
    cfg = load_config(args.config, **overrides)
    host = args.host or cfg["server"]["host"]
    port = args.port or cfg["server"]["port"]

    harness = build_harness(cfg, confirm=cfg["safety"]["confirm_motions"])
    harness.connect()
    print(f"Backend: {cfg['robot']['backend']}; cameras: {harness.backend.camera_names}")
    print(harness.observe(include_images=False).text)
    if args.start_pose:
        print(f"Moving both arms to pose '{args.start_pose}' at speed {args.start_speed} (Ctrl-C holds)...", flush=True)
        try:
            print(harness.go_to_pose(args.start_pose, "both", args.start_speed).text, flush=True)
        except KeyboardInterrupt:
            harness._hold()
            print("Start move interrupted; holding position.", flush=True)
    server = make_server(harness, host, port, cfg["server"]["token"])
    print(f"Serving on http://{host}:{port}  (Ctrl-C: stop motion, then disconnect)")

    def on_sigint(*_):
        harness.stop()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, on_sigint)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        if cfg["robot"]["backend"] != "sim":
            try:
                input("\nRobot is holding position. Support the arms, then press Enter to disconnect "
                      "(torque turns OFF and the arms go limp)... ")
            except EOFError:
                pass
        harness.disconnect()
        print("Disconnected.")


if __name__ == "__main__":
    main()
