"""YOLO product identification -- runs in its OWN venv (NOT the paddle venv).

Install once:  pip install -r requirements-yolo.txt
One-shot test: <yolo-python> detector.py --image path/to.jpg
Daemon mode:   <yolo-python> detector.py --serve --port 51971 --model models/products.pt

Why a separate process
----------------------
main.py runs on the noavx PaddlePaddle build. This script loads Ultralytics +
torch + numpy, which are incompatible with that build. It therefore lives in a
different interpreter and answers identification requests over a localhost
socket (see yolo_bridge.py). main.py only ever spawns this process and reads
JSON back -- it never imports anything from here.

No-AVX note
-----------
PyTorch CPU wheels assume AVX/AVX2; the Pentium N4200 has none. If this same
machine runs the YOLO env, prefer exporting to ONNX and running with
onnxruntime, or run the YOLO env on a machine with AVX. Ultralytics loads a
.onnx the same way as a .pt when onnxruntime is installed, so --model may point
at either.

Wire protocol (one request per frame, length-prefixed):
    request : [uint32 BE length][JPEG bytes]
    response: [uint32 BE length][JSON bytes]
    JSON     : {"ok": true, "detections": [
                    {"class": str, "confidence": float, "bbox": [x1,y1,x2,y2]}
               ]}
"""

from __future__ import annotations

import argparse
import json
import socket
import socketserver
import struct
import sys
from pathlib import Path

import cv2
import numpy as np

_LEN = struct.Struct("!I")  # 4-byte big-endian length prefix


def _load_model(model_path: Path):
    """Load a YOLO model. .pt and .onnx both go through Ultralytics."""
    from ultralytics import YOLO

    print(f"Loading YOLO model: {model_path} ...", flush=True)
    return YOLO(str(model_path))


def predict(model, frame: np.ndarray, conf: float) -> list:
    """Run one inference; return a list of detection dicts.

    Works for both detection (returns boxes) and classification (top-1 class
    with an empty bbox). The model type is auto-detected from the result.
    """
    names = getattr(model, "names", {}) or {}
    results = model.predict(frame, verbose=False)
    out = []
    for r in results:
        probs = getattr(r, "probs", None)
        if probs is not None:
            # Classification: single best class, no bounding box.
            top1 = int(getattr(probs, "top1", -1))
            out.append(
                {
                    "class": names.get(top1, str(top1)),
                    "confidence": round(float(getattr(probs, "top1conf", 0.0)), 4),
                    "bbox": [],
                }
            )
            continue
        boxes = getattr(r, "boxes", None)
        if boxes is None:
            continue
        for b in boxes:
            cls_id = int(b.cls[0])
            out.append(
                {
                    "class": names.get(cls_id, str(cls_id)),
                    "confidence": round(float(b.conf[0]), 4),
                    "bbox": [round(float(v), 1) for v in b.xyxy[0].tolist()],
                }
            )
    return out


class _Handler(socketserver.BaseRequestHandler):
    """Handle a persistent connection: read framed frames, write framed JSON."""

    def handle(self) -> None:
        model = self.server.yolo_model  # type: ignore[attr-defined]
        conf = self.server.conf  # type: ignore[attr-defined]
        while True:
            payload = self._recv_frame()
            if payload is None:
                return  # client closed
            if not payload:
                self._respond({"ok": False, "error": "empty frame"})
                continue
            try:
                buf = np.frombuffer(payload, dtype=np.uint8)
                frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if frame is None:
                    self._respond({"ok": False, "error": "decode failed"})
                    continue
                detections = predict(model, frame, conf)
                self._respond({"ok": True, "detections": detections})
            except Exception as exc:  # noqa: BLE001 - keep the daemon alive
                self._respond({"ok": False, "error": repr(exc)})

    def _recv_frame(self):
        hdr = self._recv_exact(4)
        if hdr is None:
            return None
        (n,) = _LEN.unpack(hdr)
        if n == 0:
            return b""
        return self._recv_exact(n)

    def _recv_exact(self, n: int):
        data = bytearray()
        while len(data) < n:
            chunk = self.request.recv(n - len(data))
            if not chunk:
                return None
            data.extend(chunk)
        return bytes(data)

    def _respond(self, obj: dict) -> None:
        payload = json.dumps(obj).encode("utf-8")
        self.request.sendall(_LEN.pack(len(payload)) + payload)


def serve(model_path: Path, port: int, conf: float) -> int:
    model = _load_model(model_path)

    class _Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    with _Server(("127.0.0.1", port), _Handler) as srv:
        srv.yolo_model = model  # type: ignore[attr-defined]
        srv.conf = conf  # type: ignore[attr-defined]
        print(
            f"YOLO daemon listening on 127.0.0.1:{port} (conf={conf})", flush=True
        )
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


def run_image(model_path: Path, image_path: Path, conf: float, as_json: bool) -> int:
    model = _load_model(model_path)
    frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if frame is None:
        print(f"Could not read image: {image_path}", file=sys.stderr)
        return 1
    detections = predict(model, frame, conf)
    if as_json:
        print(json.dumps({"ok": True, "detections": detections}))
        return 0
    if not detections:
        print("(no products detected)")
        return 1
    for d in detections:
        print(
            f"{d['class']:24s} conf={d['confidence']:.2f}  "
            f"bbox={[int(v) for v in d['bbox']]}"
        )
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", default="models/products.pt", help="Weights (.pt/.onnx).")
    parser.add_argument("--conf", type=float, default=0.4, help="Confidence threshold.")
    parser.add_argument("--image", default=None, help="One-shot: identify products in this image.")
    parser.add_argument("--json", action="store_true", help="One-shot: print JSON only.")
    parser.add_argument("--serve", action="store_true", help="Daemon mode (TCP server).")
    parser.add_argument("--port", type=int, default=51971, help="Daemon TCP port.")
    args = parser.parse_args(argv)

    model_path = Path(args.model)
    if not model_path.is_file():
        print(f"Model not found: {model_path}", file=sys.stderr)
        return 1

    if args.serve:
        return serve(model_path, args.port, args.conf)
    if args.image:
        return run_image(model_path, Path(args.image), args.conf, args.json)

    parser.error("provide --image <path> or --serve")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
