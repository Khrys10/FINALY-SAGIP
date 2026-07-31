import cv2
import numpy as np


# Define internal corner dimensions (e.g., a 10x7 board has 9x6 corners)
CHECKERBOARD = (3, 3)

from utils import HikRobotCamera

with HikRobotCamera(threaded=False) as cam:
    while True:
        frame = cam.get_frame()
        if frame is None:
            continue

        img = cv2.resize(frame, None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Find corners and refine
    
        # termination criteria
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

        # prepare object points, like (0,0,0), (1,0,0), (2,0,0) ....,(6,5,0)
        objp = np.zeros((6*7,3), np.float32)
        objp[:,:2] = np.mgrid[0:7,0:6].T.reshape(-1,2)

        # Arrays to store object points and image points from all the images.
        objpoints = [] # 3d point in real world space
        imgpoints = [] # 2d points in image plane.

        # Find the chess board corners
        ret, corners = cv2.findChessboardCorners(gray, (3,3), None)

        # If found, add object points, image points (after refining them)
        if ret == True:
            objpoints.append(objp)

            corners2 = cv2.cornerSubPix(gray,corners, (11,11), (-1,-1), criteria)
            imgpoints.append(corners2)

            # Draw and display the corners
            cv2.drawChessboardCorners(img, (3,3), corners2, ret)
            cv2.imshow('img', img)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print(corners_refined)
                break

    cv2.destroyAllWindows()
