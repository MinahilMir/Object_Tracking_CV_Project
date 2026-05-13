""" 
Side-by-side comparison: Main (Harris + optical flow) vs OpenCV TLD tracker.
Uses one ROI selection and the same frame size for both methods.
Optional: save with --output path.mp4
"""

import argparse
import os
import sys

import cv2
import numpy as np

from harris_detector import detect_harris_corners
from optical_flow import track_points
from tracker import update_bbox
from utils import draw_bbox, draw_points
from video_config import DEFAULT_VIDEO_PATH, FRAME_HEIGHT, FRAME_WIDTH


MIN_POINTS_REDETECT = 24


def _panel_label(img, text, color=(0, 255, 255)):
    cv2.putText(img, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 3)
    cv2.putText(img, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)


def _create_tld():
    if hasattr(cv2, "legacy"):
        return cv2.legacy.TrackerTLD_create()
    raise RuntimeError("OpenCV built without legacy trackers (need opencv-contrib-python).")


def main():
    parser = argparse.ArgumentParser(description="Compare Main vs TLD side by side.")
    parser.add_argument("--video", default=DEFAULT_VIDEO_PATH, help="Input video path")
    parser.add_argument(
        "--output",
        default="",
        help="If set, write side-by-side MP4 here (e.g. output/compare.mp4)",
    )
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print("Error opening video:", args.video)
        sys.exit(1)

    ret, first_frame = cap.read()
    if not ret:
        print("Cannot read video")
        sys.exit(1)

    first_frame = cv2.resize(first_frame, (FRAME_WIDTH, FRAME_HEIGHT))

    bbox = cv2.selectROI("Select ROI (Main + TLD)", first_frame, False)
    if bbox[2] == 0 or bbox[3] == 0:
        print("Empty ROI — exiting.")
        sys.exit(0)

    # ----- Main (Harris + OF) init -----
    prev_gray = cv2.equalizeHist(cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY))
    prev_points = detect_harris_corners(prev_gray, bbox)
    if prev_points is None:
        print("No Harris corners in ROI — try a richer texture region.")
        sys.exit(1)

    bbox_main = tuple(int(v) for v in bbox)

    # ----- TLD init -----
    tracker = _create_tld()
    ok = tracker.init(first_frame, bbox_main)
    if not ok:
        print("TLD init failed")
        sys.exit(1)

    writer = None
    if args.output:
        out_dir = os.path.dirname(os.path.abspath(args.output))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            args.output,
            fourcc,
            float(fps),
            (FRAME_WIDTH * 2, FRAME_HEIGHT),
        )
        if not writer.isOpened():
            print("Could not open VideoWriter for:", args.output)
            sys.exit(1)

    main_failed = False

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
        left = frame.copy()
        right = frame.copy()

        gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))

        if main_failed:
            draw_bbox(left, bbox_main, color=(0, 0, 255))
            cv2.putText(left, "Main LOST (frozen)", (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
            cv2.putText(left, "TLD continues on the right", (10, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 2)
        else:
            # ---------- Main branch ----------
            new_points, old_points = track_points(prev_gray, gray, prev_points)

            if new_points is None:
                seeded = detect_harris_corners(gray, bbox_main)
                if seeded is not None:
                    prev_points = seeded
                    prev_gray = gray.copy()
                    draw_bbox(left, bbox_main, color=(0, 255, 0))
                    draw_points(left, prev_points)
                    cv2.putText(left, "OF lost — reseeded corners", (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
                    dx = dy = 0.0
                    cv2.putText(left, f"dx={dx:.2f} dy={dy:.2f} pts={len(prev_points)}", (10, FRAME_HEIGHT - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
                else:
                    draw_bbox(left, bbox_main, color=(0, 0, 255))
                    cv2.putText(left, "Main LOST", (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    prev_gray = gray.copy()
                    main_failed = True
            else:
                bbox_main, dx, dy = update_bbox(bbox_main, old_points, new_points)
                x, y, w, h = bbox_main
                x = max(0, x)
                y = max(0, y)
                bbox_main = (x, y, w, h)

                pts = new_points.reshape(-1, 2)
                inside = (
                    (pts[:, 0] >= x)
                    & (pts[:, 0] <= x + w)
                    & (pts[:, 1] >= y)
                    & (pts[:, 1] <= y + h)
                )
                new_points = new_points[inside].reshape(-1, 1, 2) if inside.any() else None

                draw_bbox(left, bbox_main, color=(0, 255, 0))
                draw_points(left, new_points)

                if new_points is not None:
                    for new, old in zip(new_points, old_points[inside]):
                        x1, y1 = old.ravel()
                        x2, y2 = new.ravel()
                        cv2.line(left, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)

                if new_points is None or len(new_points) < MIN_POINTS_REDETECT:
                    seeded = detect_harris_corners(gray, bbox_main)
                    if seeded is None:
                        cv2.putText(left, "No corners left", (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                        main_failed = True
                    else:
                        prev_points = seeded
                else:
                    prev_points = new_points

                prev_gray = gray.copy()

                cv2.putText(
                    left,
                    f"dx={dx:.2f} dy={dy:.2f} pts={0 if new_points is None else len(new_points)}",
                    (10, FRAME_HEIGHT - 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2,
                )

        _panel_label(left, "Main: Harris + Optical Flow", (0, 255, 200))

        # ---------- TLD branch ----------
        ok_tld, bbox_tld = tracker.update(frame)
        if ok_tld:
            x, y, w, h = [int(v) for v in bbox_tld]
            cv2.rectangle(right, (x, y), (x + w, y + h), (0, 165, 255), 2)
            cv2.putText(right, "TLD: tracking", (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 165, 255), 2)
        else:
            cv2.putText(right, "TLD: lost", (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        _panel_label(right, "OpenCV TLD", (0, 165, 255))

        # ---------- Display ----------
        combined = np.hstack((left, right))

        if writer is not None:
            writer.write(combined)

        # Resize each panel to equal fixed size for display
        panel_w, panel_h = 720, 480
        left_display = cv2.resize(left, (panel_w, panel_h))
        right_display = cv2.resize(right, (panel_w, panel_h))

        # Add a divider line between panels
        divider = np.zeros((panel_h, 4, 3), dtype=np.uint8)
        divider[:] = (0, 255, 255)  # cyan divider

        side_by_side = np.hstack((left_display, divider, right_display))

        cv2.namedWindow("Main vs TLD", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Main vs TLD", panel_w * 2 + 4, panel_h)
        cv2.imshow("Main vs TLD", side_by_side)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()