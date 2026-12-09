import cv2
import numpy as np


def detect_changes(aligned_before, after, thresh=40, min_area=300):
    """Returns (mask, diff_map, regions). mask is 0/255, regions is a list of dicts."""
    b = cv2.GaussianBlur(aligned_before, (7, 7), 0)
    a = cv2.GaussianBlur(after, (7, 7), 0)

    diff = cv2.absdiff(b, a)
    diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)

    _, mask = cv2.threshold(diff_gray, thresh, 255, cv2.THRESH_BINARY)

    # Ignore black borders created by the warp
    valid = cv2.cvtColor(aligned_before, cv2.COLOR_BGR2GRAY) > 0
    valid = cv2.erode(valid.astype(np.uint8), np.ones((15, 15), np.uint8))
    mask = mask * valid

    # Clean up: remove small noise, fill small holes
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    # Drop small connected regions
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    clean = np.zeros_like(mask)
    regions = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area >= min_area:
            clean[labels == i] = 255
            conf = float(diff_gray[labels == i].mean() / 255.0)
            regions.append({"bbox": (int(x), int(y), int(w), int(h)),
                            "area": int(area),
                            "confidence": round(conf, 2)})
    return clean, diff_gray, regions


def make_overlay(after, mask, alpha=0.5):
    red = np.zeros_like(after)
    red[:, :, 2] = 255
    colored = np.where(mask[..., None] > 0, red, after)
    return cv2.addWeighted(after, 1 - alpha, colored, alpha, 0)


def make_heatmap(diff_gray):
    return cv2.applyColorMap(cv2.normalize(diff_gray, None, 0, 255, cv2.NORM_MINMAX),
                             cv2.COLORMAP_JET)