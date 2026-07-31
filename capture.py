"""Prove the camera works: open the webcam and show the live feed.

This is the smoke test for the whole project. If this fails, nothing else
matters, so it tries to be helpful about *why* it failed.

Usage:
    python capture.py            # auto-detect the first working camera
    python capture.py --index 1  # force a specific camera index
    python capture.py --list     # just probe indices 0..5 and report

Controls (while the window is focused):
    q or ESC  - quit
    s         - save the current frame to ./captures/
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2


def probe_indices(max_index: int = 5) -> list[int]:
    """Return the camera indices that actually deliver a frame."""
    working: list[int] = []
    for index in range(max_index + 1):
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                working.append(index)
        cap.release()
    return working


def open_camera(index: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open camera at index {index}. "
            "Try a different --index (usually 0, sometimes 1/2) or run "
            "`python capture.py --list` to see what's available."
        )
    return cap


def run_live_feed(index: int) -> int:
    cap = open_camera(index)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera {index} opened at {width}x{height}. Press 'q' or ESC to quit, 's' to save.")

    window = f"capture.py - camera {index}"
    save_dir = Path(__file__).parent / "captures"

    frames = 0
    start = time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Failed to read a frame from the camera; stopping.", file=sys.stderr)
                return 1

            frames += 1
            elapsed = time.time() - start
            fps = frames / elapsed if elapsed > 0 else 0.0

            overlay = frame.copy()
            cv2.putText(
                overlay,
                f"cam {index}  {width}x{height}  {fps:4.1f} fps",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(window, overlay)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # q or ESC
                break
            if key == ord("s"):
                save_dir.mkdir(exist_ok=True)
                path = save_dir / f"frame_{int(time.time())}.png"
                cv2.imwrite(str(path), frame)
                print(f"Saved {path}")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Open the webcam and show the live feed.")
    parser.add_argument(
        "--index",
        type=int,
        default=None,
        help="Camera index to use (default: auto-detect the first working one).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Probe camera indices 0..5, report which work, then exit.",
    )
    args = parser.parse_args()

    if args.list:
        found = probe_indices()
        if found:
            print(f"Working camera indices: {found}")
        else:
            print("No working cameras found on indices 0..5.")
        return 0 if found else 1

    index = args.index
    if index is None:
        found = probe_indices()
        if not found:
            print(
                "No working camera found. Check that a webcam is connected and not "
                "in use by another app, then retry with `python capture.py --index N`.",
                file=sys.stderr,
            )
            return 1
        index = found[0]
        print(f"Auto-detected camera index {index} (candidates: {found}).")

    return run_live_feed(index)


if __name__ == "__main__":
    raise SystemExit(main())
