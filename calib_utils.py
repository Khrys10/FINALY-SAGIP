"""
hand_eye_calibration.py

Pixel -> robot-coordinate calibration for an overhead camera + robot arm.

Given a set of (image_x, image_y) <-> (robot_x, robot_y) correspondence
points -- e.g. checkerboard corners seen by the camera, each matched to
the robot position you jogged the arm to -- this fits a 2D affine
transform so you can convert any new pixel coordinate into robot
coordinates.

ONE-TIME CALIBRATION (run once, whenever the camera/robot setup changes):

    from hand_eye_calibration import HandEyeCalibration

    calib = HandEyeCalibration()
    calib.calibrate_from_file("image_robot_points.txt")
    calib.save("hand_eye_calibration.json")

EVERYDAY USE (in any other project):

    from hand_eye_calibration import HandEyeCalibration

    calib = HandEyeCalibration()
    calib.load("hand_eye_calibration.json")

    robot_x, robot_y = calib.pixel_to_robot(image_x, image_y)
"""

import json
import numpy as np


class HandEyeCalibrationError(Exception):
    """Raised for calibration setup/usage errors."""
    pass


class HandEyeCalibration:
    """
    Fits and applies a 2D affine transform mapping camera pixel
    coordinates to robot coordinates (mm), from a set of known
    correspondence points (e.g. checkerboard corners + matching
    robot positions).
    """

    def __init__(self):
        self.camera_points = None   # (N, 2) pixel coordinates used to calibrate
        self.robot_points = None    # (N, 2) robot coordinates (mm) used to calibrate
        self.affine_matrix = None   # (2, 3): [[a, b, e], [c, d, f]]
        self.mean_error_mm = None   # calibration fit quality

    # ------------------------------------------------------------------
    # Loading correspondence points
    # ------------------------------------------------------------------

    @staticmethod
    def load_points_file(filename):
        """
        Load correspondence points from a whitespace-separated text file.

        Expected columns per line: image_x  image_y  robot_x  robot_y  [...]
        Any extra columns (e.g. a Z value) are ignored.

        Returns:
            camera_points: (N, 2) numpy array
            robot_points:  (N, 2) numpy array
        """
        data = np.loadtxt(filename)
        if data.ndim == 1:
            data = data.reshape(1, -1)

        if data.shape[1] < 4:
            raise HandEyeCalibrationError(
                f"Expected at least 4 columns (image_x, image_y, robot_x, robot_y), "
                f"got {data.shape[1]} in {filename}."
            )

        camera_points = data[:, 0:2]
        robot_points = data[:, 2:4]
        return camera_points, robot_points

    # ------------------------------------------------------------------
    # Calibration (fitting)
    # ------------------------------------------------------------------

    def calibrate(self, camera_points, robot_points):
        """
        Fit the pixel -> robot affine transform from correspondence points.

        Args:
            camera_points: (N, 2) array-like of (image_x, image_y) pixel coordinates.
            robot_points:  (N, 2) array-like of (robot_x, robot_y) coordinates (mm).

        Needs at least 3 non-collinear points. More points (e.g. a 3x3
        checkerboard grid -> 9 points) make the fit more robust to
        measurement noise, since it's solved as a least-squares fit
        across all points rather than an exact solve.
        """
        camera_points = np.asarray(camera_points, dtype=float)
        robot_points = np.asarray(robot_points, dtype=float)

        if camera_points.shape != robot_points.shape:
            raise HandEyeCalibrationError(
                "camera_points and robot_points must have the same shape."
            )
        if len(camera_points) < 3:
            raise HandEyeCalibrationError(
                "Need at least 3 correspondence points to calibrate."
            )

        self.camera_points = camera_points
        self.robot_points = robot_points
        self.affine_matrix = self._fit_affine(camera_points, robot_points)
        self.mean_error_mm = self._fit_error(camera_points, robot_points, self.affine_matrix)

        print(f"Calibration complete using {len(camera_points)} points. "
              f"Mean reprojection error: {self.mean_error_mm:.3f} mm")
        return self

    def calibrate_from_file(self, filename):
        """Load correspondence points from a text file and calibrate."""
        camera_points, robot_points = self.load_points_file(filename)
        return self.calibrate(camera_points, robot_points)

    @staticmethod
    def _fit_affine(camera_points, robot_points):
        """
        Solve for the 2x3 affine matrix mapping camera_points -> robot_points
        via linear least squares:

            robot_x = a*x + b*y + e
            robot_y = c*x + d*y + f

        This single fit captures rotation, (possibly non-uniform) scale,
        and any slight skew between the camera plane and the robot plane
        -- all in one step, using every point at once.
        """
        n = len(camera_points)
        A = np.zeros((2 * n, 6))
        b = np.zeros(2 * n)

        for i, ((x, y), (rx, ry)) in enumerate(zip(camera_points, robot_points)):
            A[2 * i] = [x, y, 1, 0, 0, 0]
            A[2 * i + 1] = [0, 0, 0, x, y, 1]
            b[2 * i] = rx
            b[2 * i + 1] = ry

        params, *_ = np.linalg.lstsq(A, b, rcond=None)
        a_, b_, e_, c_, d_, f_ = params
        return np.array([[a_, b_, e_],
                          [c_, d_, f_]])

    @staticmethod
    def _fit_error(camera_points, robot_points, affine_matrix):
        """Mean Euclidean error (mm) between fitted and actual robot points."""
        ones = np.ones((len(camera_points), 1))
        homo = np.hstack([camera_points, ones])     # (N, 3)
        predicted = homo @ affine_matrix.T           # (N, 2)
        errors = np.linalg.norm(predicted - robot_points, axis=1)
        return float(np.mean(errors))

    # ------------------------------------------------------------------
    # Using the calibration -- the function you'll call from other projects
    # ------------------------------------------------------------------

    def pixel_to_robot(self, x, y):
        """
        Convert a single pixel coordinate to robot coordinates (mm).

        Args:
            x, y: pixel coordinates from your camera/vision pipeline.

        Returns:
            (robot_x, robot_y) tuple of floats.
        """
        if self.affine_matrix is None:
            raise HandEyeCalibrationError(
                "Not calibrated yet. Call calibrate(), calibrate_from_file(), "
                "or load() first."
            )

        point = np.array([x, y, 1.0])
        robot_x, robot_y = self.affine_matrix @ point
        return float(robot_x), float(robot_y)

    # ------------------------------------------------------------------
    # Persistence -- calibrate once, reuse everywhere
    # ------------------------------------------------------------------

    def save(self, filename="hand_eye_calibration.json"):
        """Save the fitted affine matrix (and source points) to a JSON file."""
        if self.affine_matrix is None:
            raise HandEyeCalibrationError("Nothing to save -- calibrate first.")

        data = {
            "affine_matrix": self.affine_matrix.tolist(),
            "camera_points": self.camera_points.tolist(),
            "robot_points": self.robot_points.tolist(),
            "mean_error_mm": self.mean_error_mm,
        }
        with open(filename, 'w') as f:
            json.dump(data, f, indent=4)
        print(f"Calibration saved to {filename}")

    def load(self, filename="hand_eye_calibration.json"):
        """Load a previously saved calibration -- ready to call pixel_to_robot() right away."""
        try:
            with open(filename, 'r') as f:
                data = json.load(f)
        except FileNotFoundError:
            raise HandEyeCalibrationError(
                f"No calibration file found at {filename}. Run calibrate_from_file() first."
            )

        self.affine_matrix = np.array(data["affine_matrix"])
        self.camera_points = np.array(data["camera_points"])
        self.robot_points = np.array(data["robot_points"])
        self.mean_error_mm = data.get("mean_error_mm")
        print(f"Calibration loaded from {filename} (mean error: {self.mean_error_mm:.3f} mm)")
        return self