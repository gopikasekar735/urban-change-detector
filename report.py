import io
import cv2
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image,
                                Table, TableStyle)
from reportlab.lib import colors


def _img(bgr, width_cm):
    ok, buf = cv2.imencode(".png", bgr)
    h, w = bgr.shape[:2]
    width = width_cm * cm
    return Image(io.BytesIO(buf.tobytes()), width=width, height=width * h / w)


def _rgb(bgr):
    b, g, r = bgr
    return colors.Color(r / 255, g / 255, b / 255)


def _grid_style(extra=None):
    style = [("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
             ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
             ("FONTSIZE", (0, 0), (-1, -1), 9)]
    return TableStyle(style + (extra or []))


def build_pdf(before, after, overlay, heatmap, stats, regions, palette, score=None):
    out = io.BytesIO()
    doc = SimpleDocTemplate(out, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=2 * cm, bottomMargin=2 * cm)
    st = getSampleStyleSheet()
    story = [Paragraph("Urban Change Detection Report", st["Title"]), Spacer(1, 8)]

    story.append(Paragraph("Summary", st["Heading2"]))
    story.append(Paragraph(stats["text"], st["BodyText"]))
    line = (f'Severity: <b>{stats["severity"]}</b> &nbsp;|&nbsp; '
            f'Change area: {stats["pct"]:.1f}% &nbsp;|&nbsp; '
            f'Changed regions: {stats["count"]}')
    if score is not None:
        line += f' &nbsp;|&nbsp; Alignment score: {score:.2f}'
    story.append(Paragraph(line, st["BodyText"]))
    for t in stats.get("insights", []):
        story.append(Paragraph("&bull; " + t, st["BodyText"]))
    story.append(Spacer(1, 10))

    story.append(Paragraph("Before and After", st["Heading2"]))
    story.append(Table([[_img(before, 8), _img(after, 8)],
                        ["Before (aligned)", "After"]]))
    story.append(Spacer(1, 10))

    story.append(Paragraph("Detected Changes and Heatmap", st["Heading2"]))
    story.append(Table([[_img(overlay, 8), _img(heatmap, 8)],
                        ["Change overlay (numbers match the table below)",
                         "Difference heatmap (brighter = stronger change)"]]))
    story.append(Spacer(1, 10))

    if stats["types"]:
        story.append(Paragraph("Change by Type (Legend)", st["Heading2"]))
        rows = [["", "Type", "Regions", "Share of scene (%)"]]
        extra = []
        for i, (t, n) in enumerate(stats["types"].items(), start=1):
            rows.append(["", t, str(n), f'{stats["area_by_type"].get(t, 0):.2f}'])
            extra.append(("BACKGROUND", (0, i), (0, i), _rgb(palette[t])))
        story.append(Table(rows, colWidths=[1 * cm, 6 * cm, 3 * cm, 5 * cm],
                           style=_grid_style(extra)))
        story.append(Spacer(1, 10))

    if regions:
        story.append(Paragraph("Changed Regions", st["Heading2"]))
        rows = [["#", "Type", "Location", "Area (% scene)", "Confidence", "Level"]]
        for i, r in enumerate(regions, start=1):
            rows.append([str(i), r["type"], r["location"], f'{r["area_pct"]:.2f}',
                         f'{r["confidence"]:.2f}', r["level"]])
        story.append(Table(rows, repeatRows=1, style=_grid_style()))
        story.append(Spacer(1, 10))

    story.append(Paragraph("Method and Limitations", st["Heading2"]))
    story.append(Paragraph(
        "Images are aligned with SIFT features and a RANSAC homography, compared "
        "pixel by pixel, cleaned with morphology and connected-component filtering, "
        "and each region is labelled with simple colour and edge rules. Shadows, "
        "vehicles, lighting and seasonal changes can still appear as false changes.",
        st["BodyText"]))

    doc.build(story)
    return out.getvalue()