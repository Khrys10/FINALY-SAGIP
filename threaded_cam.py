"""
threaded_camera.py

Generic background-thread wrapper for non-blocking frame capture.

This contains ONLY the threading logic. It doesn't know or care whether
the frames are coming from a webcam, the HIKROBOT SDK, a video file, or
anything else -- it just repeatedly calls a `grab_fn()` you give it and
keeps the latest result ready for non-blocking `.read()` calls.

"""

import threading
import numpy as np

class ThreadedFrameGrabber:
    """
    Runs a frame-grabbing function in a background thread so callers
    always get the latest frame without blocking.

    Args:
        grab_fn: A zero-argument callable that returns (success, frame),
                 e.g. cv2.VideoCapture.read, or a small lambda/wrapper
                 around a camera's get_frame() method.

    Usage:
        grabber = ThreadedFrameGrabber(cap.read)
        success, frame = grabber.read()
        grabber.release()
    """

    def __init__(self, grab_fn):
        self._grab_fn = grab_fn
        self._lock = threading.Lock()

        # Grab one frame synchronously up front so read() never returns
        # a "nothing captured yet" result right after construction.
        self._success, self._frame = self._grab_fn()

        self._running = True
        self._thread = threading.Thread(target=self._update, daemon=True)
        self._thread.start()

    def read(self):
        """
        Return the latest captured frame (non-blocking).
        """
        with self._lock:
            frame = self._frame.copy() if self._frame is not None else None
            return self._success, frame

    def release(self) -> None:
        """
        Stop the background thread.

        Note: this only stops the polling thread -- it does NOT close or
        release the underlying camera/capture object. Do that separately
        (e.g. cap.release(), or cam.close()).
        """
        self._running = False
        self._thread.join()

    def __enter__(self) -> None:
        return self

    def __exit__(self, *_) -> None:
        self.release()

    def _update(self) -> None:
        while self._running:
            success, frame = self._grab_fn()
            with self._lock:
                self._success, self._frame = success, frame