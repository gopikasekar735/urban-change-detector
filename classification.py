import cv2
import numpy as np
from collections import Counter, defaultdict

# Colors are BGR (OpenCV order). Edit these to change the look.
PALETTES = {
    "Vivid": {
        "New construction": (0, 0, 255),
        "Demolition": (255, 0, 0),
        "Vegetation growth": (0, 200, 0),
        "Vegetation loss": (0, 140, 255),
        "Road/pavement change": (0, 255, 255),
        "Other change": (200, 0, 200),
    },
    "Colorblind-safe": {
        "New construction": (0, 94, 213),
        "Demolition": (178, 114, 0),
        "Vegetation growth": (115, 158, 0),
        "Vegetation loss": (0, 159, 230),
        "Road/pavement change": (66, 228, 240),
        "Other change": (167, 121, 204),
    },
    "Neon": {
        "New construction": (255, 0, 255),
        "Demolition": (255, 255, 0),
        "Vegetation growth": (0, 255, 128),
        "Vegetation loss": (0, 128, 255),
        "Road/pavement change": (0, 255, 255),
        "Other change": (255, 128, 0),
    },
}


def hex_color(bgr):
    b, g, r = bgr
    return f"#{r:02x}{g:02x}{b:02x}"


def _ratios(img, m):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    green = ((h > 35) & (h < 90) & (s > 40) & (v > 40))[m].mean()
    gray = (s < 40)[m].mean()
    edges = (cv2.Canny(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 100, 200) > 0)[m].mean()
    return green, gray, edges


def _location(x, y, w, h, W, H):
    cx, cy = x + w / 2, y + h / 2
    col = "left" if cx < W / 3 else "right" if cx > 2 * W / 3 else "center"
    row = "top" if cy < H / 3 else "bottom" if cy > 2 * H / 3 else "middle"
    if row == "middle" and col == "center":
        return "center"
    return f"{row}-{col}"


def _level(c):
    return "High" if c >= 0.35 else "Medium" if c >= 0.2 else "Low"


def classify_regions(aligned_before, after, mask, regions):
    H, W = mask.shape[:2]
    total = mask.size
    for r in regions:
        x, y, w, h = r["bbox"]
        m = mask[y:y + h, x:x + w] > 0
        r["location"] = _location(x, y, w, h, W, H)
        r["area_pct"] = round(100.0 * r["area"] / total, 2)
        r["level"] = _level(r["confidence"])
        if not m.any():
            r["type"] = "Other change"
            continue
        gb, rb, eb = _ratios(aligned_before[y:y + h, x:x + w], m)
        ga, ra, ea = _ratios(after[y:y + h, x:x + w], m)
        cy = y + h / 2

        if ga - gb > 0.25:
            r["type"] = "Vegetation growth"
        elif gb - ga > 0.25:
            r["type"] = "Vegetation loss"
        elif rb > 0.6 and ra > 0.6 and cy > 0.55 * H:
            r["type"] = "Road/pavement change"
        elif ea > eb * 1.3:
            r["type"] = "New construction"
        elif eb > ea * 1.3:
            r["type"] = "Demolition"
        else:
            r["type"] = "Other change"
    return regions


def colorize(after, mask, regions, palette, alpha=0.55, boxes=True):
    """Fill each changed region with its type color and number it."""
    layer = after.copy()
    for r in regions:
        x, y, w, h = r["bbox"]
        c = palette.get(r["type"], (255, 255, 255))
        m = mask[y:y + h, x:x + w] > 0
        layer[y:y + h, x:x + w][m] = c
    out = cv2.addWeighted(layer, alpha, after, 1 - alpha, 0)

    for i, r in enumerate(regions, start=1):
        x, y, w, h = r["bbox"]
        c = palette.get(r["type"], (255, 255, 255))
        if boxes:
            cv2.rectangle(out, (x, y), (x + w, y + h), c, 2)
        cx, cy = max(x, 14), max(y, 14)
        cv2.circle(out, (cx, cy), 13, c, -1)
        cv2.circle(out, (cx, cy), 13, (255, 255, 255), 1)
        cv2.putText(out, str(i), (cx - 7 if i < 10 else cx - 11, cy + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
    return out


def severity(pct):
    if pct < 2:
        return "Minor"
    if pct < 10:
        return "Moderate"
    if pct < 25:
        return "Significant"
    return "Major"


def interpret_alignment(score):
    if score is None:
        return "pre-aligned"
    if score >= 0.6:
        return "Good"
    if score >= 0.3:
        return "Fair"
    return "Poor"


def summarize(mask, regions):
    total = mask.size
    pct = 100.0 * (mask > 0).sum() / total
    counts = Counter(r["type"] for r in regions)
    area_by_type = defaultdict(float)
    for r in regions:
        area_by_type[r["type"]] += 100.0 * r["area"] / total
    area_by_type = {k: round(v, 2) for k, v in area_by_type.items()}
    sev = severity(pct)

    insights = []
    if not regions:
        text = "No significant change was detected between the two images."
    else:
        parts = [f"{n} region(s) of {t.lower()}" for t, n in counts.most_common()]
        text = (f"{sev} change: {pct:.1f}% of the scene changed across "
                f"{len(regions)} region(s): " + ", ".join(parts) + ".")
        big = max(regions, key=lambda r: r["area"])
        insights.append(f'The largest change is {big["type"].lower()} in the '
                        f'{big["location"]} of the scene ({big["area_pct"]:.1f}% of the image).')
        top_type = max(area_by_type, key=area_by_type.get)
        insights.append(f"{top_type} accounts for most of the changed area.")
        low = sum(1 for r in regions if r["level"] == "Low")
        if low / len(regions) > 0.5:
            insights.append("Most regions have low confidence. Shadows, lighting or "
                            "seasonal differences may be causing false changes.")
        if pct > 40:
            insights.append("A very large part of the scene changed. This often means "
                            "misalignment or a strong lighting difference, so check "
                            "the alignment score.")
    return {"pct": pct, "count": len(regions), "types": dict(counts),
            "area_by_type": area_by_type, "severity": sev,
            "text": text, "insights": insights}