import cv2
import numpy as np


def resize_max(img, max_side=1024):
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    return img


def normalize_lighting(src, ref):
    """Match brightness/color of src to ref (LAB mean/std transfer)."""
    src_lab = cv2.cvtColor(src, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref, cv2.COLOR_BGR2LAB).astype(np.float32)
    for c in range(3):
        s_mean, s_std = src_lab[..., c].mean(), src_lab[..., c].std() + 1e-6
        r_mean, r_std = ref_lab[..., c].mean(), ref_lab[..., c].std()
        src_lab[..., c] = (src_lab[..., c] - s_mean) * (r_std / s_std) + r_mean
    src_lab = np.clip(src_lab, 0, 255).astype(np.uint8)
    return cv2.cvtColor(src_lab, cv2.COLOR_LAB2BGR)


def align_images(before, after):
    """Warp 'before' onto 'after'. Returns (aligned_before, after, score, ok)."""
    before = resize_max(before)
    after = resize_max(after)
    after = cv2.resize(after, (before.shape[1], before.shape[0]))

    g1 = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create(nfeatures=5000)
    k1, d1 = sift.detectAndCompute(g1, None)
    k2, d2 = sift.detectAndCompute(g2, None)

    if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10:
        return before, after, 0.0, False

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = matcher.knnMatch(d1, d2, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]

    if len(good) < 10:
        return before, after, 0.0, False

    src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)

    if H is None:
        return before, after, 0.0, False

    score = float(mask.sum()) / len(good)   # inlier ratio = alignment quality
    h, w = after.shape[:2]
    aligned = cv2.warpPerspective(before, H, (w, h))
    aligned = normalize_lighting(aligned, after)
    return aligned, after, score, score >= 0.3