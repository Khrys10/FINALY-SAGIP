"""Product registry: maps YOLO class names to SKU / display metadata.

Runs in the paddle venv (imported by yolo_bridge and main). No third-party
dependencies -- just the stdlib, so adding products never risks the noavx
paddle build.

The keys here MUST match the `names` list in dataset.yaml used during YOLO
training, so that detections coming back from detector.py line up with this
table. If a class name is not listed, it falls back to using the raw class
name as both sku and display name.

You can override / extend the built-in table at runtime by pointing the
PRODUCTS_JSON env var at a JSON file of the same shape, e.g.::

    {
      "nissin_bingo": {"sku": "NB-001", "name": "Nissin Bingo Original"}
    }
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

# Builtin registry keyed by YOLO class name. Extend as you add trained classes.
# pick_z / approach_z are Magician Cartesian Z (mm) for suction height.
# Calibrate on the real belt: approach_z must clear the tallest SKU.
_BUILTIN: Dict[str, dict] = {
    "bottled_water": {
        "sku": "WATER-325",
        "name": "Water bottle 325ml",
        "pick_z": 45.0,
        "approach_z": 90.0,
    },
    "can": {
        "sku": "SARDINE-CAN",
        "name": "Sardine can",
        "pick_z": 18.0,
        "approach_z": 60.0,
    },
    "cup_noodles": {
        "sku": "CUP-NOODLE",
        "name": "Cup noodle",
        "pick_z": 55.0,
        "approach_z": 100.0,
    },
    "medicine": {
        "sku": "MEDICINE",
        "name": "Medicine",
        "pick_z": 15.0,
        "approach_z": 50.0,
    },
    "bathsoap": {
        "sku": "BATHSOAP",
        "name": "Bath soap",
        "pick_z": 20.0,
        "approach_z": 55.0,
    },
}


@dataclass(frozen=True)
class Product:
    sku: str
    name: str
    class_name: str
    extra: dict = field(default_factory=dict)


_TABLE: Optional[Dict[str, dict]] = None


def _read_classes_file(path: Path) -> List[str]:
    names: List[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            names.append(line)
    return names


def _load_table() -> Dict[str, dict]:
    table = dict(_BUILTIN)

    # When there are no builtin entries, fall back to classes.txt so the
    # registry automatically tracks whatever you label/train on (sku == name).
    if not table:
        cf = Path(__file__).resolve().parent / "classes.txt"
        if cf.is_file():
            for name in _read_classes_file(cf):
                table.setdefault(name, {"sku": name, "name": name})

    from config import PRODUCTS_JSON

    if PRODUCTS_JSON:
        path = Path(PRODUCTS_JSON)
        if path.is_file():
            try:
                table.update(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError) as exc:
                print(f"[products] could not read {path}: {exc}", flush=True)
    return table


def _table() -> Dict[str, dict]:
    global _TABLE
    if _TABLE is None:
        _TABLE = _load_table()
    return _TABLE


def lookup(class_name: str) -> Product:
    """Return product metadata for a YOLO class name (falls back gracefully)."""
    info = _table().get(class_name) or {}
    return Product(
        sku=info.get("sku", class_name),
        name=info.get("name", class_name),
        class_name=class_name,
        extra={k: v for k, v in info.items() if k not in ("sku", "name")},
    )


def pick_heights(
    class_name: Optional[str],
    *,
    fallback_pick_z: float,
    fallback_clearance_mm: float = 45.0,
) -> tuple:
    """Return (pick_z, approach_z) for suction height control."""
    if not class_name:
        return fallback_pick_z, fallback_pick_z + fallback_clearance_mm
    extra = lookup(class_name).extra
    pick_z = float(extra.get("pick_z", fallback_pick_z))
    approach_z = float(extra.get("approach_z", pick_z + fallback_clearance_mm))
    return pick_z, approach_z


def known_classes() -> List[str]:
    return sorted(_table().keys())
