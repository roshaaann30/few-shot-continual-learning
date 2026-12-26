"""Smoke-test a running API's prediction endpoints using only the standard library.

Usage: python scripts/smoke_predict.py [BASE_URL] [API_KEY]

Generates small solid-colour PNGs (red / green / blue + noise), builds a prototype model,
predicts held-out queries through ``/predict`` and ``/predict/episodic``, checks the
response schema and two error paths (415, 404), and prints a JSON summary. Exit code 1 on
any failure. Used by CI against the Docker image and for manual checks.
"""

from __future__ import annotations

import json
import random
import struct
import sys
import time
import urllib.error
import urllib.request
import uuid
import zlib
from typing import Any

COLOURS = {"red": (220, 30, 30), "green": (30, 200, 30), "blue": (30, 30, 220)}


def make_png(rgb: tuple[int, int, int], seed: int, size: int = 64) -> bytes:
    rnd = random.Random(seed)
    rows = bytearray()
    for _ in range(size):
        rows.append(0)  # filter type: none
        for _ in range(size):
            rows.extend(max(0, min(255, c + rnd.randint(-12, 12))) for c in rgb)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(rows)))
        + chunk(b"IEND", b"")
    )


def post(
    url: str, fields: list[tuple[str, str]], files: list[tuple[str, str, bytes]], key: str
) -> tuple[int, Any]:
    boundary = uuid.uuid4().hex
    body = bytearray()
    for name, value in fields:
        body += f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'.encode()
        body += value.encode() + b"\r\n"
    for name, filename, data in files:
        body += (
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; '
            f'filename="{filename}"\r\nContent-Type: image/png\r\n\r\n'
        ).encode()
        body += data + b"\r\n"
    body += f"--{boundary}--\r\n".encode()
    req = urllib.request.Request(url, data=bytes(body), method="POST")
    req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    if key:
        req.add_header("X-API-Key", key)
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def main() -> int:
    base = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")
    key = sys.argv[2] if len(sys.argv) > 2 else ""
    support = [
        ("files", f"{c}{k}.png", make_png(rgb, seed=k))
        for c, rgb in COLOURS.items()
        for k in range(3)
    ]
    labels = [("labels", c) for c in COLOURS for _ in range(3)]
    failures: list[str] = []
    summary: dict[str, Any] = {}

    t = time.perf_counter()
    code, model = post(f"{base}/prototype-models", [*labels, ("name", "smoke")], support, key)
    summary["create_model"] = {"status": code, "seconds": round(time.perf_counter() - t, 2)}
    if code != 201:
        print(json.dumps({"error": model, **summary}, indent=2))
        return 1
    mid = model["model_id"]

    correct = 0
    for c, rgb in COLOURS.items():
        code, body = post(
            f"{base}/predict", [("model_id", mid)], [("file", "q.png", make_png(rgb, 99))], key
        )
        if code != 200:
            failures.append(f"/predict {c}: {code} {body}")
            continue
        pred = body["predictions"][0]
        missing = {"model_id", "backbone", "device", "predictions", "calibration", "timing_ms"}
        missing -= set(body)
        if missing:
            failures.append(f"/predict schema missing {missing}")
        correct += pred["predicted_class"] == c
        summary.setdefault("timing_ms", []).append(body["timing_ms"]["total"])
        summary["device"], summary["calibration"] = body["device"], body["calibration"]
    summary["predict_correct"] = f"{correct}/{len(COLOURS)}"

    ep_files = [("support_files", n, d) for _, n, d in support] + [
        ("query_files", "q.png", make_png(COLOURS["green"], 7))
    ]
    code, body = post(
        f"{base}/predict/episodic", [("support_labels", v) for _, v in labels], ep_files, key
    )
    summary["episodic"] = code if code != 200 else body["predictions"][0]["predicted_class"]
    if code != 200:
        failures.append(f"/predict/episodic: {code} {body}")

    bad = [("file", "x.png", b"not an image")]
    code, _ = post(f"{base}/predict", [("model_id", mid)], bad, key)
    summary["invalid_format_status"] = code
    if code != 415:
        failures.append(f"invalid format gave {code}, expected 415")
    black = [("file", "q.png", make_png((0, 0, 0), 1))]
    code, _ = post(f"{base}/predict", [("model_id", "0" * 16)], black, key)
    summary["missing_model_status"] = code
    if code != 404:
        failures.append(f"missing model gave {code}, expected 404")

    summary["failures"] = failures
    print(json.dumps(summary, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
