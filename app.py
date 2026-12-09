import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from alignment import align_images, resize_max
from change_detection import detect_changes
from classification import (PALETTES, hex_color, classify_regions, colorize,
                            summarize, interpret_alignment)
from report import build_pdf

try:
    from streamlit_image_comparison import image_comparison
    HAS_SLIDER = True
except Exception:
    HAS_SLIDER = False

CMAPS = {"Jet": cv2.COLORMAP_JET, "Inferno": cv2.COLORMAP_INFERNO,
         "Turbo": cv2.COLORMAP_TURBO, "Viridis": cv2.COLORMAP_VIRIDIS,
         "Hot": cv2.COLORMAP_HOT}

st.set_page_config(page_title="Urban Change Detector", layout="wide")
st.title("AI-Based Before & After Urban Change Detector")
st.caption("Upload two photos of the same place. The system aligns them, finds what "
           "changed, labels each change and builds a report.")


def read_upload(f):
    return cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)


def to_pil(bgr):
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def png_bytes(img):
    return cv2.imencode(".png", img)[1].tobytes()


def make_heat(after, diff, cmap):
    norm = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)
    heat = cv2.applyColorMap(norm, cmap)
    return cv2.addWeighted(after, 0.4, heat, 0.6, 0)


with st.sidebar:
    st.header("Detection settings")
    thresh = st.slider("Change threshold", 10, 100, 40,
                       help="Higher = fewer, stronger changes only.")
    min_area = st.slider("Minimum region area (px)", 50, 2000, 300, step=50,
                         help="Higher = ignore small blobs.")
    pre_aligned = st.checkbox("Images are already aligned (satellite tiles)")

    st.header("Display settings")
    palette_name = st.selectbox("Color palette", list(PALETTES.keys()))
    alpha = st.slider("Overlay opacity", 0.1, 0.9, 0.55)
    show_boxes = st.checkbox("Show boxes", value=True)
    cmap_name = st.selectbox("Heatmap style", list(CMAPS.keys()))

c1, c2 = st.columns(2)
f_before = c1.file_uploader("Before image", type=["jpg", "jpeg", "png", "tif", "tiff"])
f_after = c2.file_uploader("After image", type=["jpg", "jpeg", "png", "tif", "tiff"])

if st.button("Detect changes", type="primary", disabled=not (f_before and f_after)):
    before = read_upload(f_before)
    after = read_upload(f_after)
    if before is None or after is None:
        st.error("Could not read one of the images.")
        st.stop()

    with st.spinner("Aligning and detecting changes..."):
        score = None
        if pre_aligned:
            before = resize_max(before)
            after = cv2.resize(resize_max(after), (before.shape[1], before.shape[0]))
            aligned = before
        else:
            aligned, after, score, ok = align_images(before, after)
            if not ok:
                st.warning("Poor alignment: the photos may be too different. "
                           "Results may contain false changes.")

        mask, diff, regions = detect_changes(aligned, after, thresh, min_area)
        regions = classify_regions(aligned, after, mask, regions)
        stats = summarize(mask, regions)

    st.session_state["res"] = dict(aligned=aligned, after=after, mask=mask, diff=diff,
                                   regions=regions, stats=stats, score=score)

res = st.session_state.get("res")
if res:
    palette = PALETTES[palette_name]
    stats, regions = res["stats"], res["regions"]
    overlay = colorize(res["after"], res["mask"], regions, palette, alpha, show_boxes)
    heat = make_heat(res["after"], res["diff"], CMAPS[cmap_name])

    st.subheader("Summary")
    st.info(stats["text"])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Severity", stats["severity"])
    m2.metric("Change area", f'{stats["pct"]:.1f}%')
    m3.metric("Changed regions", stats["count"])
    if res["score"] is None:
        m4.metric("Alignment", "Pre-aligned")
    else:
        m4.metric("Alignment score", f'{res["score"]:.2f}',
                  delta=interpret_alignment(res["score"]), delta_color="off")

    if stats["insights"]:
        st.markdown("**Key insights**")
        for t in stats["insights"]:
            st.markdown(f"- {t}")

    st.subheader("Before / After")
    if HAS_SLIDER:
        image_comparison(img1=to_pil(res["aligned"]), img2=to_pil(res["after"]),
                         label1="Before", label2="After")
    else:
        a, b = st.columns(2)
        a.image(to_pil(res["aligned"]), caption="Before")
        b.image(to_pil(res["after"]), caption="After")

    st.subheader("Detected changes")
    present = [t for t in palette if t in stats["types"]]
    if present:
        legend = " ".join(
            f'<span style="display:inline-block;width:14px;height:14px;'
            f'background:{hex_color(palette[t])};border-radius:3px;'
            f'margin:0 6px -2px 14px"></span>{t}' for t in present)
        st.markdown(legend, unsafe_allow_html=True)

    t1, t2, t3 = st.tabs(["Change overlay", "Heatmap", "Change mask"])
    t1.image(to_pil(overlay), use_container_width=True,
             caption="Each color is a change type. Numbers match the table below.")
    t2.image(to_pil(heat), use_container_width=True,
             caption="Brighter or hotter colors mean a stronger pixel difference.")
    t3.image(res["mask"], use_container_width=True,
             caption="White = pixels detected as changed.")

    if regions:
        st.subheader("Change breakdown")
        left, right = st.columns([1, 1])
        df_type = pd.DataFrame({
            "Type": list(stats["types"].keys()),
            "Regions": list(stats["types"].values()),
            "Share of scene (%)": [stats["area_by_type"].get(t, 0)
                                   for t in stats["types"]]}).set_index("Type")
        left.dataframe(df_type, use_container_width=True)
        right.bar_chart(df_type["Share of scene (%)"])

        st.subheader("Changed regions")
        st.dataframe([{"#": i, "Type": r["type"], "Location": r["location"],
                       "Area (% of scene)": r["area_pct"],
                       "Confidence": r["confidence"], "Level": r["level"]}
                      for i, r in enumerate(regions, start=1)],
                     use_container_width=True)

    with st.expander("How to read this result"):
        st.markdown(
            "- **Overlay colors** show the type of change; the legend is above the image.\n"
            "- **Severity** is based on how much of the scene changed: "
            "Minor (<2%), Moderate (<10%), Significant (<25%), Major (25%+).\n"
            "- **Confidence** is the average pixel difference inside a region. "
            "High means a strong, clear change; Low may be a shadow or lighting effect.\n"
            "- **Alignment score** is the share of matched feature points that agree "
            "on the same transformation. Below 0.3 means the photos are hard to align.\n"
            "- **Limitations:** moving vehicles, people, shadows and seasons can look "
            "like change. Region types come from simple colour and edge rules.")

    pdf = build_pdf(res["aligned"], res["after"], overlay, heat, stats, regions,
                    palette, res["score"])
    d1, d2, d3 = st.columns(3)
    d1.download_button("Download PDF report", pdf, "change_report.pdf",
                       "application/pdf")
    d2.download_button("Download overlay (PNG)", png_bytes(overlay),
                       "change_overlay.png", "image/png")
    d3.download_button("Download mask (PNG)", png_bytes(res["mask"]),
                       "change_mask.png", "image/png")