import cv2

from harris_detector import detect_harris_corners
from optical_flow import track_points
from tracker import update_bbox
from utils import draw_bbox, draw_points
from video_config import DEFAULT_VIDEO_PATH, FRAME_HEIGHT, FRAME_WIDTH


MIN_POINTS_REDETECT = 24

# ==============================
# Video Path
# ==============================

video_path = DEFAULT_VIDEO_PATH

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error opening video")
    exit()


# ==============================
# Read First Frame
# ==============================

ret, first_frame = cap.read()

if not ret:
    print("Cannot read video")
    exit()


# ==============================
# Resize Settings
# ==============================

# Resize first frame
first_frame = cv2.resize(
    first_frame,
    (FRAME_WIDTH, FRAME_HEIGHT)
)


# ==============================
# ROI Selection
# ==============================

bbox = cv2.selectROI(
    "Select Object",
    first_frame,
    False
)

x, y, w, h = bbox


# ==============================
# Convert First Frame to Gray
# ==============================

prev_gray = cv2.cvtColor(
    first_frame,
    cv2.COLOR_BGR2GRAY
)

# Improve illumination robustness
prev_gray = cv2.equalizeHist(prev_gray)


# ==============================
# Detect Initial Harris Corners
# ==============================

prev_points = detect_harris_corners(
    prev_gray,
    bbox
)

if prev_points is None:
    print("No corners detected")
    exit()


# ==============================
# Main Tracking Loop
# ==============================

while True:

    # Read next frame
    ret, frame = cap.read()

    if not ret:
        break

    # Resize frame
    frame = cv2.resize(
        frame,
        (FRAME_WIDTH, FRAME_HEIGHT)
    )

    # Convert to grayscale
    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    # Improve illumination robustness
    gray = cv2.equalizeHist(gray)

    # ==========================
    # Track Feature Points
    # ==========================

    new_points, old_points = track_points(
        prev_gray,
        gray,
        prev_points
    )

    if new_points is None:
        seeded = detect_harris_corners(gray, bbox)
        if seeded is not None:
            prev_points = seeded
            prev_gray = gray.copy()
            draw_bbox(frame, bbox)
            draw_points(frame, prev_points)
            cv2.putText(
                frame,
                "OF lost — reseeded corners",
                (10, 56),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                frame,
                f"dx=0.00 dy=0.00 pts={len(prev_points)}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
            )
            cv2.imshow("Object Tracking", frame)
            key = cv2.waitKey(30)
            if key == 27:
                break
            continue
        print("Tracking lost")
        break

    # ==========================
    # Update Bounding Box
    # ==========================

    bbox, dx, dy = update_bbox(
        bbox,
        old_points,
        new_points
    )

    x, y, w, h = bbox

    # Keep bbox inside frame
    x = max(0, x)
    y = max(0, y)

    bbox = (x, y, w, h)

    # Keep only points inside the updated bbox (reduces background drift)
    pts = new_points.reshape(-1, 2)
    inside = (
        (pts[:, 0] >= x) & (pts[:, 0] <= x + w) &
        (pts[:, 1] >= y) & (pts[:, 1] <= y + h)
    )
    new_points = new_points[inside].reshape(-1, 1, 2) if inside.any() else None

    # ==========================
    # Draw Bounding Box
    # ==========================

    draw_bbox(frame, bbox)

    # ==========================
    # Draw Tracking Points
    # ==========================

    draw_points(frame, new_points)

    # ==========================
    # Draw Motion Lines
    # ==========================

    if new_points is not None:
        for new, old in zip(new_points, old_points[inside]):

            x1, y1 = old.ravel()
            x2, y2 = new.ravel()

            cv2.line(
                frame,
                (int(x1), int(y1)),
                (int(x2), int(y2)),
                (255, 0, 0),
                2
            )

    # ==========================
    # Display Frame
    # ==========================

    cv2.putText(
        frame,
        f"dx={dx:.2f} dy={dy:.2f} pts={(0 if new_points is None else len(new_points))}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    cv2.imshow(
        "Object Tracking",
        frame
    )

    # ==========================
    # Re-detect Features
    # ==========================

    if new_points is None or len(new_points) < MIN_POINTS_REDETECT:

        prev_points = detect_harris_corners(
            gray,
            bbox
        )

        # If no points found
        if prev_points is None:
            print("No points left to track")
            break

    else:
        prev_points = new_points

    # Update previous frame
    prev_gray = gray.copy()

    # ==========================
    # Exit Key
    # ==========================

    key = cv2.waitKey(30)

    if key == 27:
        break


# ==============================
# Cleanup
# ==============================

cap.release()
cv2.destroyAllWindows()