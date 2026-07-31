"""Client that talks to the YOLO product-ID daemon WITHOUT importing torch.

Runs in the paddle venv (imported by main.py). It spawns detector.py under the
*separate* YOLO python (config.YOLO_PYTHON) as a background daemon and exchanges
frames over a localhost socket, mapping class names to SKUs via products.py.

If YOLO is not configured, not installed, or fails for any reason, every call
degrades to returning an empty list -- it logs once and never raises -- so the
OCR pipeline is completely unaffected. This is the guarantee that keeps
PaddleOCR safe while product ID is added.
"""

from __future__ import annotations

import json
import socket
import struct
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import cv2

from config import YOLO_CONF, YOLO_LOG, YOLO_MODEL, YOLO_PORT, YOLO_PYTHON

_LEN = struct.Struct("!I")
_IS_WIN = sys.platform.startswith("win")
_HERE = Path(__file__).resolve().parent


@dataclass
class ProductDetection:
    class_name: str
    confidence: float
    bbox: list  # [x1, y1, x2, y2] in the frame's pixel coords
    sku: str
    name: str


class ProductDetector:
    """Lazily start and talk to the YOLO daemon. Safe to call when unavailable."""

    def __init__(
        self,
        python: Optional[str] = YOLO_PYTHON,
        model: str = YOLO_MODEL,
        port: int = YOLO_PORT,
        conf: float = YOLO_CONF,
    ) -> None:
        self.python = python
        self.model = model
        self.port = port
        self.conf = conf
        self._proc: Optional[subprocess.Popen] = None
        self._sock: Optional[socket.socket] = None
        self._log = None
        self._unavailable = False
        self._warned: set = set()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def available(self) -> bool:
        """True if product ID is configured and not permanently disabled."""
        return bool(self.python) and not self._unavailable

    def identify(self, frame) -> List[ProductDetection]:
        """Identify products in *frame*. Returns [] on any failure."""
        if not self.available() or frame is None:
            return []
        try:
            if not self._ensure_ready():
                return []
            ok, buf = cv2.imencode(".jpg", frame)
            if not ok:
                return []
            payload = buf.tobytes()
            self._sock.sendall(_LEN.pack(len(payload)) + payload)
            resp = self._read_response()
            if resp is None:
                return []
            if not resp.get("ok"):
                self._log_once(
                    "daemon_err", f"[yolo] daemon error: {resp.get('error')}"
                )
                return []
            return self._to_detections(resp, self.conf)
        except Exception as exc:  # noqa: BLE001 - never surface into the OCR loop
            self._recover()
            self._log_once("identify", f"[yolo] identify failed: {exc}")
            return []

    def close(self) -> None:
        """Tear down socket + daemon subprocess."""
        self._recover()
        proc, self._proc = self._proc, None
        if proc and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:  # noqa: BLE001
                try:
                    proc.kill()
                except Exception:  # noqa: BLE001
                    pass
        if self._log is not None:
            try:
                self._log.close()
            except Exception:  # noqa: BLE001
                pass
            self._log = None

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    def _log_once(self, key: str, msg: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            print(msg, file=sys.stderr, flush=True)

    def _ensure_ready(self) -> bool:
        if self._sock is not None:
            return True
        if not self.python:
            self._unavailable = True
            self._log_once(
                "nopython", "[yolo] YOLO_PYTHON not set; product ID disabled."
            )
            return False
        if not self._connect():
            self._spawn()
            if not self._wait_then_connect():
                self._unavailable = True
                return False
        return True

    def _connect(self) -> bool:
        try:
            s = socket.create_connection(("127.0.0.1", self.port), timeout=2)
            s.settimeout(None)
            self._sock = s
            return True
        except OSError:
            return False

    def _spawn(self) -> None:
        args = [
            self.python,
            str(_HERE / "detector.py"),
            "--serve",
            "--port",
            str(self.port),
            "--model",
            str(self.model),
            "--conf",
            str(self.conf),
        ]
        kwargs = {}
        if _IS_WIN:
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        try:
            YOLO_LOG.parent.mkdir(parents=True, exist_ok=True)
            self._log = open(YOLO_LOG, "ab", buffering=0)
        except OSError:
            self._log = subprocess.DEVNULL
        print(
            f"[yolo] starting daemon: {self.python} detector.py --serve "
            f"--port {self.port} (log: {YOLO_LOG})",
            file=sys.stderr,
            flush=True,
        )
        self._proc = subprocess.Popen(
            args, stdout=self._log, stderr=subprocess.STDOUT, **kwargs
        )

    def _wait_then_connect(self, timeout: float = 60.0) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._proc and self._proc.poll() is not None:
                self._log_once(
                    "died", "[yolo] daemon exited during startup; product ID disabled."
                )
                return False
            if self._connect():
                return True
            time.sleep(0.5)
        self._log_once(
            "timeout", "[yolo] daemon did not become ready in time; product ID disabled."
        )
        return False

    def _read_response(self):
        hdr = self._recv_exact(4)
        if hdr is None:
            return None
        (n,) = _LEN.unpack(hdr)
        payload = self._recv_exact(n)
        if payload is None:
            return None
        try:
            return json.loads(payload.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            self._log_once("badjson", f"[yolo] bad response: {exc}")
            return None

    def _recv_exact(self, n: int):
        data = bytearray()
        sock = self._sock
        while len(data) < n:
            chunk = sock.recv(n - len(data))
            if not chunk:
                return None
            data.extend(chunk)
        return bytes(data)

    def _recover(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    @staticmethod
    def _to_detections(resp: dict, conf: float) -> List[ProductDetection]:
        from products import lookup

        out: List[ProductDetection] = []
        for d in resp.get("detections", []):
            confidence = float(d.get("confidence", 0.0))
            # Drop low-confidence guesses so an empty/unrelated frame doesn't
            # get force-labeled. (A classifier always returns a top-1 class.)
            if confidence < conf:
                continue
            cls = d.get("class", "?")
            prod = lookup(cls)
            out.append(
                ProductDetection(
                    class_name=cls,
                    confidence=confidence,
                    bbox=list(d.get("bbox") or []),
                    sku=prod.sku,
                    name=prod.name,
                )
            )
        return out
