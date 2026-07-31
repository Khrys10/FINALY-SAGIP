"""Train the product-identification YOLO model (run in the YOLO venv).

    <yolo-python> train_yolo.py --data dataset.yaml --epochs 100 --imgsz 640

Expects an Ultralytics-style dataset laid out next to this file::

    datasets/products/images/{train,val}/*.jpg
    datasets/products/labels/{train,val}/*.txt   # one .txt per image

Label format per line: <class_index> <x_center> <y_center> <width> <height>
(all coordinates normalised 0..1). class_index indexes into dataset.yaml
`names`, and those names must match the keys in products.py so detections map
back to a SKU.

To collect a training set quickly you can save live frames with main.py's
's' key, then annotate them (e.g. with `labelImg` / `Roboflow`).

When training finishes, copy the best weights to models/products.pt (the path
config.YOLO_MODEL points at), then start main.py with YOLO_PYTHON set.
"""

from __future__ import annotations

import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", default=str(HERE / "dataset.yaml"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--model", default="yolov8n.pt", help="Base weights to start from.")
    parser.add_argument("--name", default="products")
    parser.add_argument("--project", default=str(HERE / "runs"))
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        name=args.name,
        project=args.project,
    )
    print(
        "\nTraining done. Copy runs/.../products/weights/best.pt to "
        f"{HERE / 'models' / 'products.pt'} (config.YOLO_MODEL)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
