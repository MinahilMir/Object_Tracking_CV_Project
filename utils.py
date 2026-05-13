import cv2


def draw_bbox(frame, bbox, color=(0, 255, 0)):

    x, y, w, h = bbox

    cv2.rectangle(
        frame,
        (x, y),
        (x + w, y + h),
        color,
        2
    )


def draw_points(frame, points, color=(0, 0, 255)):

    if points is None:
        return

    for point in points:

        x, y = point.ravel()

        cv2.circle(
            frame,
            (int(x), int(y)),
            4,
            color,
            -1
        )