"""Train a YOLO product CLASSIFIER on the folder dataset (run in the yolo-env).

    .\\yolo-env\\Scripts\\python.exe train_cls.py

Expects datasets/products-cls/{train,val}/{class}/ produced by prepare_cls.py.
When finished, copy runs/products-cls/weights/best.pt to models/products.pt.
"""

from __future__ import annotations

import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", default=str(HERE / "datasets" / "products-cls"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--model", default="yolov8n-cls.pt")
    parser.add_argument("--name", default="products-cls")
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
        "\nDone. Copy the best weights to models/products.pt:\n"
        f"  {args.project}/{args.name}/weights/best.pt"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
