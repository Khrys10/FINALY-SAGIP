"""

Reusable wrapper around the HIKROBOT MVS camera SDK -- with built-in
background-thread frame grabbing, so get_frame() never blocks your
inference loop waiting on the SDK.

"""

import cv2
import numpy as np
from ctypes import cast, POINTER

from hikrobot.hikrobot_sdk import DeviceManager, CameraDevice
from hikrobot.MvImport.CameraParams_header import MV_CC_DEVICE_INFO
from threaded_cam import ThreadedFrameGrabber


class HikRobotCameraError(Exception):
    """Raised for any camera setup/acquisition failure."""
    pass


class HikRobotCamera:
    def __init__(self, device_index=0, exposure_time=80000.0, gain=10.0,
                 gamma=1.0, timeout_ms=1000, threaded=True):
        """
        Args:
            device_index:  Index of the HIKROBOT device to open (if more than one).
            exposure_time: Exposure time in microseconds.
            gain:          Sensor gain.
            gamma:         Gamma correction value.
            timeout_ms:    Per-frame grab timeout in milliseconds.
            threaded:      If True (default), frames are grabbed continuously
                            in a background thread and get_frame() is
                            non-blocking. If False, get_frame() blocks on
                            the SDK each call.
        """
        self.device_index = device_index
        self.exposure_time = exposure_time
        self.gain = gain
        self.gamma = gamma
        self.timeout_ms = timeout_ms
        self.threaded = threaded

        self.cam = None
        self._is_open = False
        self._is_grabbing = False
        self._grabber = None  # ThreadedFrameGrabber, created in start() when threaded=True

    # ---------------------------------------------------------------- #
    # Device discovery
    # ---------------------------------------------------------------- #

    @staticmethod
    def enumerate_devices():
        """Enumerate all connected HIKROBOT devices."""
        try:
            device_list = DeviceManager.enumerate()
        except RuntimeError as e:
            raise HikRobotCameraError(f"Device enumeration failed: {e}")

        print("Devices Found:", device_list.nDeviceNum)
        if device_list.nDeviceNum == 0:
            raise HikRobotCameraError("No cameras found.")
        return device_list

    @staticmethod
    def select_device(device_list, index=0):
        """Select a device from the enumerated list by index."""
        return cast(device_list.pDeviceInfo[index], POINTER(MV_CC_DEVICE_INFO)).contents

    # ---------------------------------------------------------------- #
    # Lifecycle
    # ---------------------------------------------------------------- #

    def open(self):
        """Find and open the camera. Must be called before start()."""
        device_list = self.enumerate_devices()
        device_info = self.select_device(device_list, self.device_index)
        self.cam = CameraDevice(device_info)

        if not self.cam.create_handle_and_open():
            raise HikRobotCameraError("Failed to open camera.")

        self._is_open = True
        print("Camera Opened Successfully.")
        return self

    def configure(self):
        """Apply camera parameters (exposure, gain, white balance, gamma)."""
        if not self._is_open:
            raise HikRobotCameraError("Camera must be open before configuring.")

        cam = self.cam
        cam.set_value("ExposureAuto", 0)
        cam.set_value("ExposureTime", self.exposure_time)
        cam.set_value("GainAuto", "Off")
        cam.set_value("Gain", self.gain)
        cam.set_value("BalanceWhiteAuto", "Once")
        cam.set_value("GammaEnable", True)
        cam.set_value("Gamma", self.gamma)
        return self

    def start(self):
        """Configure the camera, start grabbing, and (if threaded) launch
        the background frame-grabbing thread."""
        if not self._is_open:
            raise HikRobotCameraError("Camera must be open before starting.")

        self.configure()
        self.cam.start_grabbing()
        self._is_grabbing = True
        print("Grabbing started.")

        if self.threaded:
            self._grabber = ThreadedFrameGrabber(self._grab_once)

        return self

    def stop(self):
        """Stop the background thread (if any) and stop grabbing frames
        (camera handle stays open)."""
        if self._grabber is not None:
            self._grabber.release()
            self._grabber = None
        if self._is_grabbing:
            self.cam.stop_grabbing()
            self._is_grabbing = False

    def close(self):
        """Stop grabbing, close and destroy the camera handle."""
        self.stop()
        if self._is_open:
            self.cam.close_and_destroy()
            self._is_open = False
        print("Successfully Closed and Exited Camera.")

    # ---------------------------------------------------------------- #
    # Frame acquisition -- the part you'll call from other projects
    # ---------------------------------------------------------------- #

    def get_frame(self):
        """
        Return the latest frame as a BGR NumPy array (OpenCV format).

        If threaded=True (default), this is non-blocking: it returns
        whatever frame the background thread most recently grabbed.
        If threaded=False, this blocks on the SDK for each call.

        Call this whenever you need the latest frame -- e.g. once per loop
        iteration. Returns None if no frame is available/couldn't be
        retrieved, so always check for that before using the result.
        """
        if not self._is_grabbing:
            raise HikRobotCameraError("Camera is not grabbing. Call start() first.")

        if self.threaded:
            success, frame = self._grabber.read()
        else:
            success, frame = self._grab_once()

        return frame if success else None

    def _grab_once(self):
        """
        Blocking single-frame grab + conversion.

        Returns:
            Tuple of (success: bool, frame: np.ndarray BGR or None).
            Used directly for blocking reads (threaded=False), and as the
            grab function fed into ThreadedFrameGrabber for threaded reads.
        """
        frame_data = self.cam.get_one_frame(self.timeout_ms)
        if frame_data is None:
            print("Failed to get Frame Data.")
            return False, None

        raw_bytes, frame_info = frame_data
        frame = self._to_bgr(raw_bytes, frame_info)
        return frame is not None, frame

    def _to_bgr(self, raw_bytes, frame_info):
        """Convert raw camera bytes into an OpenCV-ready BGR image."""
        rgb_bytes = self.cam.convert_to_rgb(raw_bytes, frame_info)
        if not rgb_bytes:
            print("Failed to convert frame data.")
            return None

        img_np = np.frombuffer(rgb_bytes, dtype=np.uint8)
        img_np = img_np.reshape((frame_info.nHeight, frame_info.nWidth, 3))
        return cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    # ---------------------------------------------------------------- #
    # Context manager support: `with HikRobotCamera() as cam:`
    # ---------------------------------------------------------------- #

    def __enter__(self):
        self.open()
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        # Don't suppress exceptions
        return False
    
