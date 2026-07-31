"""Cross-environment configuration: OCR (paddle) + YOLO product identification.

This module runs inside the *paddle* venv (the one main.py runs in). It only
holds paths and settings as strings and numbers -- it never imports torch or
paddle. The YOLO inference itself runs in a SEPARATE venv (see
requirements-yolo.txt) and is reached over a localhost socket
(see yolo_bridge.py + detector.py).

Why two environments
--------------------
PaddleOCR here needs the noavx PaddlePaddle 2.4.2 build under Python 3.8.
Ultralytics/YOLO needs PyTorch plus a newer numpy. Those two stacks cannot
share one interpreter: the newer numpy ABI crashes the noavx paddle build
with "Illegal instruction". So YOLO is kept fully isolated behind a process
boundary, and this file is the only place the two configs meet.

Override any of these via environment variables before launching main.py.
"""

from __future__ import annotations

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _env(name: str, default=None):
    v = os.environ.get(name)
    return v if v else default


# Path to the YOLO venv's Python interpreter. REQUIRED to enable product ID.
#   Windows: set YOLO_PYTHON=C:\\path\\to\\yolo-env\\Scripts\\python.exe
#   Linux:   export YOLO_PYTHON=/path/to/yolo-env/bin/python
# Leave unset to disable product ID (OCR keeps working unchanged).
YOLO_PYTHON = _env("YOLO_PYTHON")

# Trained YOLO weights (.pt or exported .onnx) to load in the daemon.
YOLO_MODEL = _env("YOLO_MODEL", str(HERE / "models" / "products.pt"))

# localhost port the YOLO daemon listens on. Must be free on this machine.
YOLO_PORT = int(_env("YOLO_PORT", "51971"))

# Minimum confidence to DISPLAY a product. Below this, a frame is treated as
# "no product". Tune up (e.g. 0.7) if you still see false labels on empty frames.
YOLO_CONF = float(_env("YOLO_CONF", "0.5"))

# Optional JSON file overriding the product table in products.py.
PRODUCTS_JSON = _env("PRODUCTS_JSON")

# Where the YOLO daemon's stdout/stderr is captured for debugging.
YOLO_LOG = Path(_env("YOLO_LOG", str(HERE / "yolo_daemon.log")))
