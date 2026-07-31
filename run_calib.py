"""
calibrate_example.py

Example usage of hand_eye_calibration.py.

Run this once whenever you re-do your checkerboard calibration. It fits
the pixel -> robot transform from your recorded points and saves it to
a JSON file you can load from any other project.
"""

from calib_utils import HandEyeCalibration


def run_calibration():
    """One-time step: fit and save the calibration."""
    calib = HandEyeCalibration()
    calib.calibrate_from_file("image_robot_points.txt")
    calib.save("hand_eye_calibration.json")
    return calib


def use_calibration_elsewhere():
    """
    This is the pattern to copy into your OTHER projects/programs:
    just load the saved calibration and call pixel_to_robot().
    """
    calib = HandEyeCalibration()
    calib.load("hand_eye_calibration.json")

    # Replace these with the (x, y) pixel coordinates you detect
    # (e.g. from object detection, a checkerboard corner, etc.)
    detected_x, detected_y = 955, 610

    robot_x, robot_y = calib.pixel_to_robot(detected_x, detected_y)
    print(f"Detected pixel ({detected_x}, {detected_y}) -> "
          f"Robot coordinates ({robot_x:.2f}, {robot_y:.2f}) mm")


if __name__ == "__main__":
    run_calibration()
    print('done')
    use_calibration_elsewhere()