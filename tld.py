import cv2

from video_config import DEFAULT_VIDEO_PATH, FRAME_HEIGHT, FRAME_WIDTH

# open video
video_path = DEFAULT_VIDEO_PATH

cap = cv2.VideoCapture(video_path)
# read first frame
ret, frame = cap.read()

# check if frame loaded
if not ret:
    print("Error: Could not load video")
    exit()

# ---------------------------------------------------
# resize frame (same as main / compare)
# ---------------------------------------------------
frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

# select object from resized frame
bbox = cv2.selectROI("Frame", frame, False)

# create TLD tracker
tracker = cv2.legacy.TrackerTLD_create()

# initialize tracker
tracker.init(frame, bbox)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # resize every frame
    frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

    # update tracker
    success, bbox = tracker.update(frame)

    if success:

        # get bounding box coordinates
        x, y, w, h = [int(v) for v in bbox]

        # draw rectangle around tracked object
        cv2.rectangle(frame,
                      (x, y),
                      (x + w, y + h),
                      (0, 255, 0),
                      2)

        cv2.putText(frame,
                    "Tracking",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2)

    else:

        cv2.putText(frame,
                    "Lost",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2)

    # show output
    cv2.imshow("TLD Tracker", frame)

    # press ESC to exit
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()