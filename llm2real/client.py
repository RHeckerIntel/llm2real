"""HTTP client for the harness server, plus ``llm2real call`` for manual testing."""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from llm2real.harness import Result

DEFAULT_URL = os.environ.get("LLM2REAL_URL", "http://127.0.0.1:8765")


class RemoteExecutor:
    def __init__(self, url: str = DEFAULT_URL, token: str | None = None, timeout: float = 300.0):
        self.url = url.rstrip("/")
        self.token = token or os.environ.get("LLM2REAL_TOKEN")
        self.timeout = timeout

    def _request(self, method: str, path: str, payload: dict | None = None) -> Any:
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(self.url + path, data=data, method=method)
        req.add_header("Content-Type", "application/json")
        if self.token:
            req.add_header("X-Token", self.token)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read())

    def health(self) -> dict:
        return self._request("GET", "/health")

    def call(self, name: str, args: dict[str, Any]) -> Result:
        try:
            if name == "stop":
                return Result.from_json(self._request("POST", "/stop", {}))
            return Result.from_json(self._request("POST", "/call", {"name": name, "args": args}))
        except urllib.error.URLError as error:
            return Result(f"Harness server unreachable at {self.url}: {error}", is_error=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Call one harness tool, e.g. llm2real call observe")
    ap.add_argument("name", help="tool name (or 'stop')")
    ap.add_argument("args", nargs="?", default="{}", help="JSON arguments")
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--save-images", type=Path, help="folder to write returned images to")
    a = ap.parse_args(argv)
    result = RemoteExecutor(a.url).call(a.name, json.loads(a.args))
    print(result.text)
    if a.save_images and result.images:
        a.save_images.mkdir(parents=True, exist_ok=True)
        for name, data in result.images:
            path = a.save_images / f"{name}.jpg"
            path.write_bytes(data)
            print(f"saved {path}")
    raise SystemExit(1 if result.is_error else 0)


if __name__ == "__main__":
    main()
