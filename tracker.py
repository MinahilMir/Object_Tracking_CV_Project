import numpy as np


def compute_centroid(points):

    centroid = np.mean(points, axis=0)

    return centroid.ravel()


def update_bbox(bbox, old_points, new_points):

    x, y, w, h = bbox

    # Robust motion estimate: median point displacement (rejects outliers)
    flow = new_points.reshape(-1, 2) - old_points.reshape(-1, 2)
    dx, dy = np.median(flow, axis=0)

    # Snappier follow for fast motion; median flow already rejects outliers
    alpha = 0.98
    dx *= alpha
    dy *= alpha

    # Update bbox position (rounding preserves slow/subpixel motion better than int truncation)
    x = int(round(x + dx))
    y = int(round(y + dy))

    return (x, y, w, h), float(dx), float(dy)