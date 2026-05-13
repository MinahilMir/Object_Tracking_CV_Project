import cv2
import numpy as np


def detect_harris_corners(gray_frame, bbox):

    x, y, w, h = bbox

    # Extract ROI
    roi = gray_frame[y:y+h, x:x+w]

    # Blur for stability
    roi = cv2.GaussianBlur(roi, (5, 5), 0)

    # Detect corners
    corners = cv2.goodFeaturesToTrack(
        roi,
        maxCorners=350,
        qualityLevel=0.0004,
        minDistance=4,
        blockSize=7,
        useHarrisDetector=True,
        k=0.04,
    )

    if corners is None:
        return None

    # Convert ROI coordinates to full-frame coordinates
    corners[:, 0, 0] += x
    corners[:, 0, 1] += y

    return corners