"""Synthetic financial document renderer with known native DPI and provenance.

Uses reportlab (PDF vector canvas in points, 72 pt = 1 inch) + pypdfium2
rasterization + Matplotlib's bundled TrueType fonts so rendering is identical
on Windows and Colab Linux with zero GTK/Cairo system dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from reportlab.lib.colors import Color
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as rl_canvas
import pypdfium2 as pdfium

# Strict train/dev vs held-out test font partition (D3 generalization).
TRAIN_DEV_FONTS: tuple[str, ...] = (
    "DejaVuSans",
    "DejaVuSans-Bold",
    "DejaVuSerif",
    "DejaVuSerif-Bold",
    "DejaVuSansMono",
)
HELDOUT_TEST_FONTS: tuple[str, ...] = (
    "STIXGeneral",
    "STIXGeneral-Bold",
    "cmr10",
    "cmss10",
    "cmtt10",
)

# Strict train/dev vs held-out test layout template partition (D3 generalization).
TRAIN_DEV_LAYOUTS: tuple[str, ...] = (
    "inv_modern",
    "inv_classic_grid",
    "receipt_thermal",
    "receipt_itemized",
    "cert_voucher",
    "statement_ledger",
)
HELDOUT_TEST_LAYOUTS: tuple[str, ...] = (
    "inv_sidebar",
    "tax_form",
)

DEFAULT_NATIVE_DPIS: tuple[int, ...] = (150, 200, 300, 450, 600)

_FONT_FILE_MAP: dict[str, str] = {
    "DejaVuSans": "DejaVuSans.ttf",
    "DejaVuSans-Bold": "DejaVuSans-Bold.ttf",
    "DejaVuSerif": "DejaVuSerif.ttf",
    "DejaVuSerif-Bold": "DejaVuSerif-Bold.ttf",
    "DejaVuSansMono": "DejaVuSansMono.ttf",
    "STIXGeneral": "STIXGeneral.ttf",
    "STIXGeneral-Bold": "STIXGeneralBol.ttf",
    "cmr10": "cmr10.ttf",
    "cmss10": "cmss10.ttf",
    "cmtt10": "cmtt10.ttf",
}

_REGISTERED_FONTS: set[str] = set()

_VENDORS = (
    "Northbridge Supplies Ltd",
    "Harborview Logistics Inc",
    "Redwood Office Systems",
    "Summit Print & Mail Co",
    "Clearwater Industrial",
    "Kestrel Packaging Group",
    "Meridian Data Services",
    "Alderbrook Hardware LLC",
)
_ITEMS = (
    "Laser Toner Cartridge",
    "A4 Archival Paper Case",
    "Thermal Receipt Rolls",
    "Courier Freight Service",
    "Cloud Backup Storage",
    "Network Patch Cables",
    "Binding Combs Pack",
    "Asset Label Stickers",
    "Annual Support Retainer",
    "Calibration Inspection",
)


@dataclass(frozen=True)
class DocumentRegion:
    """Exact pixel bounding box and provenance for a rendered page element."""

    bbox: tuple[int, int, int, int]  # (x0, y0, x1, y1) in top-left image coords
    kind: str  # amount | line_item | header | table_cell | logo | stamp | date
    text: str
    font_family: str
    font_size_pt: float
    bg_rgb: tuple[int, int, int]
    native_dpi: int


@dataclass
class RenderedDocument:
    """A synthetic document rasterized at a known native DPI."""

    doc_id: str
    source_group_id: str
    template_id: str
    font_family: str
    native_dpi: int
    image_rgb: np.ndarray  # uint8 (H, W, 3)
    regions: list[DocumentRegion]
    paper_rgb: tuple[int, int, int]
    page_size_pt: tuple[float, float]


def get_bundled_font_path(font_name: str) -> Path:
    """Return path to a bundled Matplotlib TrueType font file."""
    if font_name not in _FONT_FILE_MAP:
        raise ValueError(f"Unknown font name: {font_name!r}")
    ttf_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    path = ttf_dir / _FONT_FILE_MAP[font_name]
    if not path.exists():
        raise FileNotFoundError(f"Bundled font file missing: {path}")
    return path


def ensure_font_registered(font_name: str) -> str:
    """Register a bundled TrueType font once with reportlab."""
    if font_name not in _REGISTERED_FONTS:
        font_path = get_bundled_font_path(font_name)
        pdfmetrics.registerFont(TTFont(font_name, str(font_path)))
        _REGISTERED_FONTS.add(font_name)
    return font_name


def _pt_rect_to_px_bbox(
    x_pt: float,
    y_pt: float,
    w_pt: float,
    h_pt: float,
    page_h_pt: float,
    scale_x: float,
    scale_y: float,
    img_w: int,
    img_h: int,
) -> tuple[int, int, int, int]:
    x0 = max(0, min(img_w - 1, int(round(x_pt * scale_x))))
    x1 = max(x0 + 1, min(img_w, int(round((x_pt + w_pt) * scale_x))))
    # PDF origin is bottom-left; raster origin is top-left.
    y0 = max(0, min(img_h - 1, int(round((page_h_pt - (y_pt + h_pt)) * scale_y))))
    y1 = max(y0 + 1, min(img_h, int(round((page_h_pt - y_pt) * scale_y))))
    return (x0, y0, x1, y1)


def _rasterize_pdf(pdf_bytes: bytes, native_dpi: int, target_size: tuple[int, int]) -> np.ndarray:
    """Rasterize page 0 of a PDF at exact native_dpi, then fit to target_size (H, W)."""
    pdf = pdfium.PdfDocument(pdf_bytes)
    try:
        page = pdf[0]
        # pdfium scale=1.0 corresponds to 72 DPI.
        bitmap = page.render(scale=native_dpi / 72.0)
        pil_img = bitmap.to_pil().convert("RGB")
        page.close()
    finally:
        pdf.close()

    arr = np.asarray(pil_img, dtype=np.uint8)
    target_h, target_w = target_size
    if arr.shape[0] != target_h or arr.shape[1] != target_w:
        import cv2

        interp = cv2.INTER_AREA if (arr.shape[0] > target_h or arr.shape[1] > target_w) else cv2.INTER_CUBIC
        arr = cv2.resize(arr, (target_w, target_h), interpolation=interp)
    return arr


def _make_record_region(
    raw_regions: list[dict[str, Any]],
    x_pt: float,
    y_pt: float,
    w_pt: float,
    h_pt: float,
    kind: str,
    text: str,
    font_family: str,
    font_size_pt: float,
    bg_rgb: tuple[int, int, int],
) -> None:
    raw_regions.append(
        {
            "x_pt": x_pt,
            "y_pt": y_pt,
            "w_pt": w_pt,
            "h_pt": h_pt,
            "kind": kind,
            "text": text,
            "font_family": font_family,
            "font_size_pt": font_size_pt,
            "bg_rgb": bg_rgb,
        }
    )


def render_synthetic_document(
    doc_id: str,
    source_group_id: str,
    template_id: str,
    font_family: str,
    native_dpi: int,
    seed: int,
    target_size: tuple[int, int] = (256, 256),
) -> RenderedDocument:
    """Render a seeded financial document at a known native DPI with exact region metadata."""
    rng = np.random.default_rng(seed)
    ensure_font_registered(font_family)
    # Use a compatible bold-ish face for headings when available without leaking heldout fonts.
    heading_font = font_family
    if f"{font_family}-Bold" in _FONT_FILE_MAP:
        heading_font = ensure_font_registered(f"{font_family}-Bold")

    target_h, target_w = target_size
    page_w_pt = 400.0
    page_h_pt = page_w_pt * (target_h / float(target_w))

    # Subtle paper tint variation (kept bright, realistic scanned stock).
    base_tone = int(rng.integers(244, 254))
    paper_rgb = (
        int(np.clip(base_tone + rng.integers(-3, 2), 238, 255)),
        int(np.clip(base_tone + rng.integers(-3, 2), 238, 255)),
        int(np.clip(base_tone + rng.integers(-6, 1), 232, 255)),
    )
    accent_palettes = [
        (32, 62, 108),
        (28, 92, 74),
        (92, 46, 46),
        (58, 58, 72),
        (45, 76, 110),
    ]
    accent = accent_palettes[int(rng.integers(0, len(accent_palettes)))]
    ink = (22, 24, 28)

    buf = io.BytesIO()
    c = rl_canvas.Canvas(buf, pagesize=(page_w_pt, page_h_pt))
    c.setFillColor(Color(paper_rgb[0] / 255.0, paper_rgb[1] / 255.0, paper_rgb[2] / 255.0))
    c.rect(0, 0, page_w_pt, page_h_pt, fill=1, stroke=0)

    raw_regions: list[dict[str, Any]] = []
    margin = 34.0
    content_w = page_w_pt - 2 * margin
    top = page_h_pt - margin

    vendor = str(_VENDORS[int(rng.integers(0, len(_VENDORS)))])
    inv_no = f"INV-{int(rng.integers(10000, 99999))}"
    date_str = f"2025-{int(rng.integers(1, 13)):02d}-{int(rng.integers(1, 29)):02d}"

    # Template-specific header/sidebar layout
    is_sidebar = template_id == "inv_sidebar"
    is_tax = template_id == "tax_form"
    is_cert = template_id == "cert_voucher"
    is_receipt = template_id in {"receipt_thermal", "receipt_itemized"}

    x_left = margin
    if is_sidebar:
        c.setFillColor(Color(accent[0] / 255.0, accent[1] / 255.0, accent[2] / 255.0))
        c.rect(margin - 6, margin, 74, page_h_pt - 2 * margin, fill=1, stroke=0)
        x_left = margin + 78
        content_w = page_w_pt - x_left - margin
    elif template_id == "inv_modern":
        c.setFillColor(Color(accent[0] / 255.0, accent[1] / 255.0, accent[2] / 255.0))
        c.rect(margin, top - 34, content_w, 30, fill=1, stroke=0)
    elif is_tax:
        c.setStrokeColor(Color(ink[0] / 255.0, ink[1] / 255.0, ink[2] / 255.0))
        c.setLineWidth(1.5)
        c.rect(margin, margin, content_w, page_h_pt - 2 * margin, fill=0, stroke=1)
    elif is_cert:
        c.setStrokeColor(Color(accent[0] / 255.0, accent[1] / 255.0, accent[2] / 255.0))
        c.setLineWidth(2.0)
        c.rect(margin + 4, margin + 4, content_w - 8, page_h_pt - 2 * margin - 8, fill=0, stroke=1)

    # Geometric logo badge (stays inside safe margin)
    logo_x, logo_y, logo_s = x_left + 4, top - 30, 22.0
    c.setFillColor(Color(accent[0] / 255.0, accent[1] / 255.0, accent[2] / 255.0))
    if template_id == "inv_modern":
        c.setFillColor(Color(0.95, 0.96, 0.98))
    c.rect(logo_x, logo_y, logo_s, logo_s, fill=1, stroke=0)
    c.setFillColor(Color(paper_rgb[0] / 255.0, paper_rgb[1] / 255.0, paper_rgb[2] / 255.0))
    c.circle(logo_x + logo_s / 2, logo_y + logo_s / 2, logo_s * 0.25, fill=1, stroke=0)
    _make_record_region(
        raw_regions, logo_x, logo_y, logo_s, logo_s, "logo", "LOGO", font_family, 8.0, paper_rgb
    )

    # Header text
    header_color = (248, 248, 250) if template_id == "inv_modern" else ink
    header_bg = accent if template_id == "inv_modern" else paper_rgb
    c.setFillColor(Color(header_color[0] / 255.0, header_color[1] / 255.0, header_color[2] / 255.0))
    title_fs = 13.0 if not is_receipt else 11.5
    c.setFont(heading_font, title_fs)
    hdr_x = x_left + 32
    hdr_y = top - 23
    title_text = vendor if not is_tax else f"TAX FORM 1099 - {vendor[:16]}"
    c.drawString(hdr_x, hdr_y, title_text)
    _make_record_region(
        raw_regions,
        hdr_x,
        hdr_y - 4,
        min(content_w - 38, 210),
        title_fs + 6,
        "header",
        title_text,
        heading_font,
        title_fs,
        header_bg,
    )

    # Meta row (invoice number + date)
    meta_y = top - 56
    c.setFillColor(Color(ink[0] / 255.0, ink[1] / 255.0, ink[2] / 255.0))
    meta_fs = 9.5
    c.setFont(font_family, meta_fs)
    c.drawString(x_left + 4, meta_y, f"Ref: {inv_no}")
    date_txt = f"Date: {date_str}"
    date_x = x_left + content_w - 110
    c.drawString(date_x, meta_y, date_txt)
    _make_record_region(
        raw_regions,
        date_x - 2,
        meta_y - 4,
        104,
        meta_fs + 7,
        "date",
        date_txt,
        font_family,
        meta_fs,
        paper_rgb,
    )

    # Horizontal divider
    rule_y = meta_y - 12
    c.setStrokeColor(Color(0.55, 0.57, 0.60))
    c.setLineWidth(0.8)
    c.line(x_left, rule_y, x_left + content_w, rule_y)

    # Line items table
    n_rows = 3 if page_h_pt < 360 else 5
    row_h = max(20.0, min(30.0, (rule_y - (margin + 72)) / max(1, n_rows)))
    y_cursor = rule_y - row_h - 6
    body_fs = 9.0 if is_receipt else 9.5
    subtotal = 0.0

    for idx in range(n_rows):
        if template_id == "inv_classic_grid" or is_tax:
            c.setStrokeColor(Color(0.75, 0.77, 0.80))
            c.setLineWidth(0.5)
            c.rect(x_left, y_cursor - 4, content_w, row_h, fill=0, stroke=1)
        elif idx % 2 == 0 and template_id in {"statement_ledger", "inv_modern"}:
            c.setFillColor(Color(0.92, 0.93, 0.95))
            c.rect(x_left, y_cursor - 4, content_w, row_h, fill=1, stroke=0)

        row_bg = (
            (235, 237, 242)
            if (idx % 2 == 0 and template_id in {"statement_ledger", "inv_modern"})
            else paper_rgb
        )
        item_name = str(_ITEMS[int(rng.integers(0, len(_ITEMS)))])
        qty = int(rng.integers(1, 9))
        unit_price = float(np.round(rng.uniform(18.0, 420.0), 2))
        line_total = round(qty * unit_price, 2)
        subtotal += line_total

        c.setFillColor(Color(ink[0] / 255.0, ink[1] / 255.0, ink[2] / 255.0))
        c.setFont(font_family, body_fs)
        text_y = y_cursor + row_h * 0.28
        desc_text = f"{item_name} x{qty}"
        c.drawString(x_left + 4, text_y, desc_text)
        _make_record_region(
            raw_regions,
            x_left + 2,
            text_y - 3,
            content_w * 0.62,
            body_fs + 7,
            "line_item",
            desc_text,
            font_family,
            body_fs,
            row_bg,
        )

        amt_str = f"${line_total:,.2f}"
        amt_w = 78.0
        amt_x = x_left + content_w - amt_w - 4
        c.drawRightString(x_left + content_w - 6, text_y, amt_str)
        _make_record_region(
            raw_regions,
            amt_x,
            text_y - 3,
            amt_w,
            body_fs + 7,
            "amount",
            amt_str,
            font_family,
            body_fs,
            row_bg,
        )
        y_cursor -= row_h

    # Totals block
    tax = round(subtotal * 0.08, 2)
    grand_total = round(subtotal + tax, 2)
    tot_y = max(margin + 36, y_cursor - 10)
    c.setStrokeColor(Color(accent[0] / 255.0, accent[1] / 255.0, accent[2] / 255.0))
    c.setLineWidth(1.0)
    c.line(x_left + content_w * 0.45, tot_y + 18, x_left + content_w, tot_y + 18)

    c.setFillColor(Color(ink[0] / 255.0, ink[1] / 255.0, ink[2] / 255.0))
    tot_fs = 11.5
    c.setFont(heading_font, tot_fs)
    total_str = f"${grand_total:,.2f}"
    c.drawString(x_left + content_w * 0.45, tot_y, "TOTAL:")
    c.drawRightString(x_left + content_w - 6, tot_y, total_str)
    _make_record_region(
        raw_regions,
        x_left + content_w - 102,
        tot_y - 4,
        98,
        tot_fs + 8,
        "amount",
        total_str,
        heading_font,
        tot_fs,
        paper_rgb,
    )

    # Subtle stamp / approval box on bottom-left (guaranteed inside safe margin)
    stamp_x, stamp_y, stamp_w, stamp_h = x_left + 4, margin + 12, 86.0, 22.0
    c.setStrokeColor(Color(accent[0] / 255.0, accent[1] / 255.0, accent[2] / 255.0))
    c.setLineWidth(1.0)
    c.rect(stamp_x, stamp_y, stamp_w, stamp_h, fill=0, stroke=1)
    c.setFillColor(Color(accent[0] / 255.0, accent[1] / 255.0, accent[2] / 255.0))
    c.setFont(heading_font, 8.5)
    stamp_txt = "APPROVED" if not is_cert else "VERIFIED"
    c.drawString(stamp_x + 12, stamp_y + 7, stamp_txt)
    _make_record_region(
        raw_regions,
        stamp_x,
        stamp_y,
        stamp_w,
        stamp_h,
        "stamp",
        stamp_txt,
        heading_font,
        8.5,
        paper_rgb,
    )

    c.showPage()
    c.save()

    image_rgb = _rasterize_pdf(buf.getvalue(), native_dpi=native_dpi, target_size=target_size)
    scale_x = target_w / page_w_pt
    scale_y = target_h / page_h_pt

    regions = [
        DocumentRegion(
            bbox=_pt_rect_to_px_bbox(
                r["x_pt"],
                r["y_pt"],
                r["w_pt"],
                r["h_pt"],
                page_h_pt,
                scale_x,
                scale_y,
                target_w,
                target_h,
            ),
            kind=r["kind"],
            text=r["text"],
            font_family=r["font_family"],
            font_size_pt=r["font_size_pt"],
            bg_rgb=r["bg_rgb"],
            native_dpi=native_dpi,
        )
        for r in raw_regions
    ]

    return RenderedDocument(
        doc_id=doc_id,
        source_group_id=source_group_id,
        template_id=template_id,
        font_family=font_family,
        native_dpi=native_dpi,
        image_rgb=image_rgb,
        regions=regions,
        paper_rgb=paper_rgb,
        page_size_pt=(page_w_pt, page_h_pt),
    )


def render_text_patch(
    text: str,
    font_family: str,
    font_size_pt: float,
    box_size_px: tuple[int, int],  # (height, width)
    fg_rgb: tuple[int, int, int] = (22, 24, 28),
    bg_rgb: tuple[int, int, int] = (248, 248, 246),
    native_dpi: int = 300,
    align_right: bool = False,
) -> np.ndarray:
    """Render an isolated text patch at a specified native DPI for font/amount splicing."""
    ensure_font_registered(font_family)
    h_px, w_px = box_size_px
    h_px = max(8, int(h_px))
    w_px = max(8, int(w_px))
    scale = 72.0 / float(max(72, native_dpi))
    page_w_pt = w_px * scale
    page_h_pt = h_px * scale

    buf = io.BytesIO()
    c = rl_canvas.Canvas(buf, pagesize=(page_w_pt, page_h_pt))
    c.setFillColor(Color(bg_rgb[0] / 255.0, bg_rgb[1] / 255.0, bg_rgb[2] / 255.0))
    c.rect(0, 0, page_w_pt, page_h_pt, fill=1, stroke=0)

    c.setFillColor(Color(fg_rgb[0] / 255.0, fg_rgb[1] / 255.0, fg_rgb[2] / 255.0))
    fs_pt = max(4.0, min(font_size_pt, page_h_pt * 0.72))
    c.setFont(font_family, fs_pt)
    baseline_y = max(1.0, (page_h_pt - fs_pt * 0.75) * 0.5)
    if align_right:
        c.drawRightString(page_w_pt - 1.5, baseline_y, text)
    else:
        c.drawString(1.5, baseline_y, text)
    c.showPage()
    c.save()

    return _rasterize_pdf(buf.getvalue(), native_dpi=native_dpi, target_size=(h_px, w_px))
