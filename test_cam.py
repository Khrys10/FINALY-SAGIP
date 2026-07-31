import cv2
from utils import HikRobotCamera

with HikRobotCamera(threaded=False) as cam:
    while True:
        frame = cam.get_frame()
        if frame is None:
            continue

        img = cv2.resize(frame, None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA)

        cv2.imshow("Cam", imgq)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cv2.destroyAllWindows()
