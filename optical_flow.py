import cv2
import numpy as np


def _lk_track(prev_gray, current_gray, prev_points, win_size, max_step):
    lk_params = dict(
        winSize=(win_size, win_size),
        maxLevel=6,
        criteria=(
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            40,
            0.01,
        ),
        flags=getattr(
            cv2,
            "OPENCV_OPTICAL_FLOW_LK_GET_MIN_EIGEN_VALS",
            0,
        ),
        minEigThreshold=1e-5,
    )

    new_points, status, _err = cv2.calcOpticalFlowPyrLK(
        prev_gray,
        current_gray,
        prev_points,
        None,
        **lk_params,
    )

    if new_points is None:
        return None, None

    good_new = new_points[status == 1]
    good_old = prev_points[status == 1]

    filtered_new = []
    filtered_old = []

    for new, old in zip(good_new, good_old):
        x1, y1 = old.ravel()
        x2, y2 = new.ravel()
        distance = float(np.hypot(x2 - x1, y2 - y1))
        if distance <= max_step:
            filtered_new.append(new)
            filtered_old.append(old)

    if len(filtered_new) == 0:
        return None, None

    filtered_new = np.array(filtered_new).reshape(-1, 1, 2)
    filtered_old = np.array(filtered_old).reshape(-1, 1, 2)
    return filtered_new, filtered_old


def track_points(prev_gray, current_gray, prev_points):
    h, w = prev_gray.shape[:2]
    # Allow large jumps on fast motion; scales with resolution
    max_step = max(64.0, 0.22 * float(np.hypot(w, h)))

    # Tighter window first (precise); wider retry if too few inliers
    new_points, old_points = None, None
    for win_size in (41, 71):
        new_points, old_points = _lk_track(
            prev_gray, current_gray, prev_points, win_size, max_step
        )
        if new_points is not None and len(new_points) >= 8:
            return new_points, old_points

    return None, None
