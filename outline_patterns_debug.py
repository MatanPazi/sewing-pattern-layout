"""
#!/usr/bin/env python3
outline_patterns_debug.py

How to run:
python outline_patterns_debug.py --pdf FULL.pdf --pages 0-3
cmd to generate a single .exe file:
uv run pyinstaller --noconfirm --clean --name SewingPatternLayout --collect-all PySide6 --collect-all matplotlib --collect-all shapely --collect-all pymupdf --collect-all pikepdf outline_patterns_debug.py
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from collections import defaultdict

import fitz
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

import matplotlib as mpl
from matplotlib.patches import Polygon as MplPolygon
from shapely.geometry import Point
from shapely.ops import polygonize, unary_union

import json
from place_patterns import place_from_json


# ------------------------------------------------------------------
# Multi-page assembly helpers
# ------------------------------------------------------------------

class AssembledPage:
    """Minimal page-like object so the existing detect_* functions keep working."""
    def __init__(self, paths, rect, text_spans=None):
        self._paths = paths
        self.rect = rect
        self.mediabox = rect
        self.cropbox = rect
        self.rotation = 0
        self.text_spans = text_spans or []

    def get_drawings(self):
        return self._paths

def _find_large_rectangles(page, min_area_ratio=0.55, min_side_ratio=0.60):
    """
    Return list of candidate content rectangles on a page.
    Prefers a single 're' operator; also accepts 4-line rectangles.
    """
    drawings = page.get_drawings()
    page_area = page.rect.width * page.rect.height
    candidates = []

    for path in drawings:
        items = path.get("items", [])
        if not items:
            continue

        # Case 1: pure rectangle operator
        if len(items) == 1 and items[0][0] == "re":
            r = items[0][1]
            w, h = r.width, r.height
            if (w * h >= min_area_ratio * page_area and
                w >= min_side_ratio * page.rect.width and
                h >= min_side_ratio * page.rect.height):
                candidates.append(fitz.Rect(r))
            continue

        # Case 2: four long axis-aligned lines that form a rectangle
        # (simplified but works for most pattern borders)
        segs = path_to_segments(path)
        if len(segs) < 4:
            continue
        # ... (you can expand this later if needed)

    return candidates


def _detect_content_rect(doc, page_numbers):
    """
    Look for a large rectangle that exists on *every* page of the given list.
    Returns the median rectangle (in page coordinates) or None.
    """
    if not page_numbers:
        return None

    all_rects = []
    for pno in page_numbers:
        page = doc[pno]
        rects = _find_large_rectangles(page)
        if not rects:
            return None          # must exist on every page
        # take the largest one on this page
        largest = max(rects, key=lambda r: r.width * r.height)
        all_rects.append(largest)

    # All pages have a large rect → check they are similar
    widths  = [r.width  for r in all_rects]
    heights = [r.height for r in all_rects]
    if (max(widths)  - min(widths)  > 8.0 or
        max(heights) - min(heights) > 8.0):
        return None

    # Return a representative rectangle (median position + size)
    med_x0 = float(np.median([r.x0 for r in all_rects]))
    med_y0 = float(np.median([r.y0 for r in all_rects]))
    med_w  = float(np.median(widths))
    med_h  = float(np.median(heights))
    return fitz.Rect(med_x0, med_y0, med_x0 + med_w, med_y0 + med_h)


def compute_assembly_layout(ref_doc, ref_pages, instr_doc, instr_pages, overlap=0.0):
    """
    Decide tile size + grid + per-page transforms once.
    Overflow is measured on ref_doc/ref_pages (use the pattern layer).
    Content rect is taken from instr_doc when possible.
    """
    import numpy as np

    if not ref_pages:
        raise ValueError("No pages given for layout")

    content_rect = _detect_content_rect(instr_doc, instr_pages)

    if content_rect is not None:
        tile_w = content_rect.width
        tile_h = content_rect.height
        print(f"Content rectangle detected: {tile_w:.1f} × {tile_h:.1f}")
    else:
        sample = ref_doc[ref_pages[0]]
        tile_w = sample.rect.width
        tile_h = sample.rect.height
        content_rect = None
        print("No consistent content rectangle – using full page size")

    n = len(ref_pages)
    horizontal_overflow = False
    vertical_overflow = False

    ref_x0 = content_rect.x0 if content_rect else 0.0
    ref_y0 = content_rect.y0 if content_rect else 0.0
    ref_x1 = content_rect.x1 if content_rect else tile_w
    ref_y1 = content_rect.y1 if content_rect else tile_h

    for pno in ref_pages:
        page = ref_doc[pno]
        for path in page.get_drawings():
            for item in path.get("items", []):
                op = item[0]
                pts = []
                if op == "l":
                    pts = [item[1], item[2]]
                elif op == "c":
                    pts = item[1:]
                elif op == "re":
                    r = item[1]
                    pts = [fitz.Point(r.x0, r.y0), fitz.Point(r.x1, r.y1)]
                elif op == "qu":
                    q = item[1]
                    pts = [q.ul, q.ur, q.lr, q.ll]

                for pt in pts:
                    p = fitz.Point(pt)
                    if p.x > ref_x1 + 1.0 or p.x < ref_x0 - 1.0:
                        horizontal_overflow = True
                    if p.y > ref_y1 + 1.0 or p.y < ref_y0 - 1.0:
                        vertical_overflow = True

    if horizontal_overflow and not vertical_overflow:
        cols, rows = n, 1
        print("Detected horizontal extension: arranging pages in a single row")
    elif vertical_overflow and not horizontal_overflow:
        cols, rows = 1, n
        print("Detected vertical extension: arranging pages in a single column")
    else:
        sample = ref_doc[ref_pages[0]]
        if sample.rect.width >= sample.rect.height:
            cols, rows = n, 1
            print("No clear overflow detected, defaulting to horizontal layout (landscape)")
        else:
            cols, rows = 1, n
            print("No clear overflow detected, defaulting to vertical layout (portrait)")

    print(f"Using grid {rows}×{cols}")

    # pno → Matrix (same for pattern and lines)
    page_transforms = {}
    for idx, pno in enumerate(ref_pages):
        row = idx // cols
        col = idx % cols
        tx = col * (tile_w - overlap)
        ty = row * (tile_h - overlap)
        if content_rect is not None:
            tx -= content_rect.x0
            ty -= content_rect.y0
        page_transforms[pno] = fitz.Matrix(1, 0, 0, 1, tx, ty)

    return {
        "content_rect": content_rect,
        "tile_w": tile_w,
        "tile_h": tile_h,
        "grid": (cols, rows),
        "overlap": overlap,
        "page_transforms": page_transforms,
        "ref_pages": list(ref_pages),
    }


def assemble_pages_with_layout(doc, pages, layout):
    """
    Place every page of `doc` listed in `pages` using a shared layout.
    """
    tile_w = layout["tile_w"]
    tile_h = layout["tile_h"]
    page_transforms = layout["page_transforms"]
    cols, rows = layout["grid"]
    content_rect = layout["content_rect"]
    overlap = layout["overlap"]

    global_paths = []
    global_text_spans = []
    all_x = []
    all_y = []
    used_transforms = []

    for idx, pno in enumerate(pages):
        page = doc[pno]
        mat = page_transforms.get(pno)
        if mat is None:
            # Page not in layout ref set: place by index with same grid rules
            row = idx // cols
            col = idx % cols
            tx = col * (tile_w - overlap)
            ty = row * (tile_h - overlap)
            if content_rect is not None:
                tx -= content_rect.x0
                ty -= content_rect.y0
            mat = fitz.Matrix(1, 0, 0, 1, tx, ty)
        used_transforms.append((pno, mat))
        tx, ty = mat.e, mat.f

        for path in page.get_drawings():
            new_items = []
            xs = []
            ys = []

            for item in path.get("items", []):
                op = item[0]
                if op == "l":
                    p1 = fitz.Point(item[1]) * mat
                    p2 = fitz.Point(item[2]) * mat
                    new_items.append(("l", p1, p2))
                    xs.extend([p1.x, p2.x])
                    ys.extend([p1.y, p2.y])
                elif op == "c":
                    pts = [fitz.Point(p) * mat for p in item[1:]]
                    new_items.append(("c", *pts))
                    for p in pts:
                        xs.append(p.x)
                        ys.append(p.y)
                elif op == "re":
                    r = fitz.Rect(item[1]) * mat
                    new_items.append(("re", r, item[2] if len(item) > 2 else 1))
                    xs.extend([r.x0, r.x1])
                    ys.extend([r.y0, r.y1])
                elif op == "qu":
                    q = item[1]
                    ul = fitz.Point(q.ul) * mat
                    ur = fitz.Point(q.ur) * mat
                    lr = fitz.Point(q.lr) * mat
                    ll = fitz.Point(q.ll) * mat
                    new_items.append(("l", ul, ur))
                    new_items.append(("l", ur, lr))
                    new_items.append(("l", lr, ll))
                    new_items.append(("l", ll, ul))
                    xs.extend([ul.x, ur.x, lr.x, ll.x])
                    ys.extend([ul.y, ur.y, lr.y, ll.y])
                else:
                    new_items.append(item)

            new_path = dict(path)
            new_path["items"] = new_items
            if xs and ys:
                new_path["rect"] = fitz.Rect(min(xs), min(ys), max(xs), max(ys))
            else:
                new_path["rect"] = fitz.Rect(tx, ty, tx + tile_w, ty + tile_h)

            global_paths.append(new_path)
            all_x.extend(xs)
            all_y.extend(ys)

        # Text spans (assembled coords). Same indent as "for path in page.get_drawings()"
        try:
            td = page.get_text("dict")
            n_before = len(global_text_spans)
            for block in (td or {}).get("blocks") or []:
                if block.get("type") != 0:
                    continue
                for line in block.get("lines") or []:
                    d = line.get("dir") or (1.0, 0.0)
                    try:
                        dx, dy = float(d[0]), float(d[1])
                    except Exception:
                        dx, dy = 1.0, 0.0
                    L = math.hypot(dx, dy) or 1.0
                    dx, dy = dx / L, dy / L
                    ux, uy = dy, -dx
                    for span in line.get("spans") or []:
                        try:
                            text = (span.get("text") or "").strip()
                            if not text:
                                continue
                            bb = span.get("bbox")
                            if not bb or len(bb) < 4:
                                continue
                            r = fitz.Rect(
                                float(bb[0]), float(bb[1]),
                                float(bb[2]), float(bb[3]),
                            ) * mat
                            cx = 0.5 * (r.x0 + r.x1)
                            cy = 0.5 * (r.y0 + r.y1)
                            try:
                                size = float(span.get("size") or 0.0)
                            except Exception:
                                size = 0.0
                            global_text_spans.append({
                                "text": text,
                                "bbox": [float(r.x0), float(r.y0),
                                         float(r.x1), float(r.y1)],
                                "origin": (float(cx), float(cy)),
                                "dir": [float(dx), float(dy)],
                                "up": [float(ux), float(uy)],
                                "size": size,
                                "page": int(pno),
                            })
                        except Exception:
                            continue
            print(
                f"  assemble page {pno}: +{len(global_text_spans) - n_before} spans "
                f"(total {len(global_text_spans)})",
                flush=True,
            )
        except Exception as e:
            print(f"  assemble page {pno}: text FAILED: {e}", flush=True)

    if not all_x:
        global_rect = fitz.Rect(0, 0, tile_w, tile_h)
    else:
        pad = 30.0
        global_rect = fitz.Rect(
            min(all_x) - pad,
            min(all_y) - pad,
            max(all_x) + pad,
            max(all_y) + pad,
        )

    print(f"Final canvas: {global_rect.width:.1f} × {global_rect.height:.1f}")
    return {
        "paths": global_paths,
        "global_rect": global_rect,
        "content_rect": content_rect,
        "tile_w": tile_w,
        "tile_h": tile_h,
        "grid": (cols, rows),
        "page_transforms": used_transforms,
        "layout": layout,
        "text_spans": global_text_spans,
    }


def assemble_pages(pattern_doc, pattern_pages,
                   instr_doc, instr_pages,
                   overlap=0.0):
    """
    Back-compat wrapper: layout from pattern pages, place those pages only.
    Prefer compute_assembly_layout + assemble_pages_with_layout in main().
    """
    layout = compute_assembly_layout(
        pattern_doc, pattern_pages, instr_doc, instr_pages, overlap=overlap,
    )
    return assemble_pages_with_layout(pattern_doc, pattern_pages, layout)

# Helpers

def fit_dialog_on_screen(dlg, margin: int = 24) -> None:
    """
    Keep dialog fully inside the usable screen (excludes taskbar/dock).
    Call after resize / setMinimum*, before exec().
    """
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtCore import QRect

    screen = QGuiApplication.primaryScreen()
    if screen is None:
        return
    # Prefer the screen the dialog is on, if already placed
    win_screen = dlg.screen() if hasattr(dlg, "screen") else None
    if win_screen is not None:
        screen = win_screen

    avail: QRect = screen.availableGeometry()
    max_w = max(320, avail.width() - 2 * margin)
    max_h = max(240, avail.height() - 2 * margin)

    w = min(dlg.width(), max_w)
    h = min(dlg.height(), max_h)
    dlg.resize(w, h)

    x = avail.x() + (avail.width() - w) // 2
    y = avail.y() + (avail.height() - h) // 2
    dlg.move(x, y)

def label_point_inside(poly, tolerance=0.5):
    """
    Point suitable for a label: inside the polygon, near the visual center.
    poly: Shapely Polygon (any units).
    Returns (x, y).
    """
    from shapely.geometry import Polygon

    if poly is None or poly.is_empty:
        return (0.0, 0.0)
    if poly.geom_type == "MultiPolygon":
        poly = max(poly.geoms, key=lambda g: g.area)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty or poly.geom_type != "Polygon":
        c = poly.centroid
        return (float(c.x), float(c.y))

    try:
        from shapely.ops import polylabel
        # tolerance in the same units as poly (cm in place_patterns, PDF units in debug)
        pt = polylabel(poly, tolerance=tolerance)
        return (float(pt.x), float(pt.y))
    except Exception:
        pt = poly.representative_point()
        return (float(pt.x), float(pt.y))

def dist(a, b):
    """Euclidean distance between two (x, y) points."""
    return math.hypot(a[0] - b[0], a[1] - b[1])

def _unit_dir(a, b):
    """Unit vector from a → b. Returns (0,0) if degenerate."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    L = math.hypot(dx, dy)
    if L < 1e-12:
        return (0.0, 0.0)
    return (dx / L, dy / L)

def path_to_segments(path, n_bezier=8):
    """
    Convert one PyMuPDF drawing path into straight segments.
    n_bezier: samples per cubic (8 = arrows stay small; 32 = smoother outlines).
    """
    segments = []
    for item in path.get("items", []):
        op = item[0]
        if op == "l":
            p1, p2 = item[1], item[2]
            segments.append(((p1.x, p1.y), (p2.x, p2.y)))
        elif op == "re":
            r = item[1]
            segments.extend([
                ((r.x0, r.y0), (r.x1, r.y0)),
                ((r.x1, r.y0), (r.x1, r.y1)),
                ((r.x1, r.y1), (r.x0, r.y1)),
                ((r.x0, r.y1), (r.x0, r.y0)),
            ])
        elif op == "c":
            p0, p1, p2, p3 = item[1], item[2], item[3], item[4]
            ts = np.linspace(0, 1, n_bezier)
            pts = []
            for t in ts:
                x = (
                    (1 - t) ** 3 * p0.x
                    + 3 * (1 - t) ** 2 * t * p1.x
                    + 3 * (1 - t) * t ** 2 * p2.x
                    + t ** 3 * p3.x
                )
                y = (
                    (1 - t) ** 3 * p0.y
                    + 3 * (1 - t) ** 2 * t * p1.y
                    + 3 * (1 - t) * t ** 2 * p2.y
                    + t ** 3 * p3.y
                )
                pts.append((x, y))
            for a, b in zip(pts[:-1], pts[1:]):
                segments.append((a, b))
        elif op == "qu":
            q = item[1]
            segments.extend([
                ((q.ul.x, q.ul.y), (q.ur.x, q.ur.y)),
                ((q.ur.x, q.ur.y), (q.lr.x, q.lr.y)),
                ((q.lr.x, q.lr.y), (q.ll.x, q.ll.y)),
                ((q.ll.x, q.ll.y), (q.ul.x, q.ul.y)),
            ])
    return segments


def color_key(c):
    """Quantize a PDF colour to a hashable RGB tuple (or None)."""
    if not c:
        return None
    return tuple(round(float(x), 3) for x in c[:3])


def segments_bbox(segments):
    """Axis-aligned bounding box of a list of segments."""
    if not segments:
        return (0.0, 0.0, 0.0, 0.0)
    xs = [p[0] for s in segments for p in s]
    ys = [p[1] for s in segments for p in s]
    return (min(xs), min(ys), max(xs), max(ys))

def step_lines_detect(page, out_dir: Path, stem: str, assembled=None, **kwargs):
    """
    Detect grain/fold lines, then write debug TXT + PNG (same style as steps 1–5).
    """
    lines = detect_special_lines(page, **kwargs)
    n_grain = sum(1 for o in lines if o["type"] == "grain")
    n_fold = sum(1 for o in lines if o["type"] == "fold")

    print(f"  grain={n_grain}  fold={n_fold}  total={len(lines)}")
    for i, obj in enumerate(lines):
        print(
            f"  [{i}] {obj['type']:5s}  score={obj['score']}  "
            f"shaft={obj['shaft']['length']:.1f}  "
            f"segs={obj['shaft']['num_segments']}  "
            f"arrows={len(obj['arrows'])}"
        )

    summary_path = out_dir / f"{stem}_lines_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("LINES – grain / fold\n")
        f.write(f"  grain : {n_grain}\n")
        f.write(f"  fold  : {n_fold}\n")
        f.write(f"  total : {len(lines)}\n")
        for i, obj in enumerate(lines):
            sh = obj["shaft"]
            f.write(
                f"  [{i}] type={obj['type']}  score={obj['score']}  "
                f"shaft_len={sh['length']:.1f}  segs={sh['num_segments']}  "
                f"arrows={len(obj['arrows'])}  path_ids={sh.get('path_ids', [])}\n"
            )
            f.write(f"      endpoints : {sh['endpoints']}\n")
            f.write(f"      shaft segments ({len(sh['segments'])}):\n")
            for s in sh["segments"]:
                f.write(f"        {s[0]} -> {s[1]}\n")
            n_arrow_seg = sum(len(a["segments"]) for a in obj["arrows"])
            f.write(f"      arrow segments ({n_arrow_seg}):\n")
            for a in obj["arrows"]:
                for s in a["segments"]:
                    f.write(f"        {s[0]} -> {s[1]}\n")
            if obj.get("crossbars"):
                f.write(f"      crossbars : {len(obj['crossbars'])}\n")
    print(f"LINES summary → {summary_path}")

    png_path = out_dir / f"{stem}_lines.png"
    _draw_lines_debug(page, lines, png_path, assembled=assembled)
    print(f"LINES image   → {png_path}")
    return lines


def step1_read_and_draw(page, out_dir: Path, stem: str, min_segment_length: float = 0.5):
    """
    Step 1: extract every stroked path, convert to segments, save debug
    PNG + text summary. No geometric processing yet.

    Returns
    -------
    records : list of dicts (one per original path)
    all_segments : flat list of ((x1,y1),(x2,y2))
    """
    drawings = page.get_drawings()
    records = []
    all_segments = []

    for idx, path in enumerate(drawings):
        color = path.get("color")
        width = float(path.get("width") or 0.0)
        if color is None and width <= 0:
            continue

        segs = path_to_segments(path, n_bezier=32)
        if not segs:
            continue

        length = sum(dist(a, b) for a, b in segs)
        if length < min_segment_length:
            continue

        rec = {
            "path_id": idx,
            "color": color_key(color),
            "width": round(width, 2),
            "segments": segs,
            "length": length,
            "style": (color_key(color),),
        }
        records.append(rec)
        all_segments.extend(segs)

    # --- text summary ---
    summary_path = out_dir / f"{stem}_step1_summary.txt"
    bbox = segments_bbox(all_segments)
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("STEP 1 – paths as-is\n")
        f.write(f"  paths kept     : {len(records)}\n")
        f.write(f"  segments total : {len(all_segments)}\n")
        f.write(f"  bbox           : {bbox}\n")
        if records:
            lengths = [r["length"] for r in records]
            f.write(f"  path length    : min={min(lengths):.2f}  max={max(lengths):.2f}\n")
            by_colour = defaultdict(int)
            for r in records:
                by_colour[r["color"]] += 1
            f.write(f"  distinct colours: {len(by_colour)}\n")
            for col, n in sorted(by_colour.items(), key=lambda x: -x[1])[:15]:
                f.write(f"    {col}: {n} paths\n")
        f.write("\nPer-path detail (first 40):\n")
        for r in records[:40]:
            f.write(
                f"  path {r['path_id']:4d}  colour={r['color']}  "
                f"width={r['width']}  segs={len(r['segments']):3d}  "
                f"len={r['length']:.1f}\n"
            )
        if len(records) > 40:
            f.write(f"  … and {len(records) - 40} more paths\n")
    print(f"Step 1 summary → {summary_path}")

    # --- PNG ---
    png_path = out_dir / f"{stem}_step1_paths.png"
    _draw_segments_debug(
        all_segments,
        records,
        page_rect=page.rect,
        out_path=png_path,
        title="STEP 1 – paths as-is (no snap / no union)",
    )
    print(f"Step 1 image   → {png_path}")

    return records, all_segments

def step1_5_merge_and_simplify(
    records,
    out_dir: Path,
    stem: str,
    min_segments_for_merge: int = 1500,
    endpoint_join: float = 1.5,
    dash_gap_max: float = 2.0,
    collinear_dot_min: float = 0.998,
    lateral_tol: float = 0.75,
    simplify_dev: float = 0.35,
):
    """
    Step 1.5 – merge fragmented collinear/dash strokes, then light simplify.

    Runs only when total segment count >= min_segments_for_merge so ordinary
    PDFs are left unchanged.

    Returns (records, all_segments) in the same format as step 1.
    """
    segs_in = []
    for rec in records:
        segs_in.extend(rec["segments"])

    n_in_seg = len(segs_in)
    n_in_path = len(records)

    if n_in_seg < min_segments_for_merge:
        print(
            f"  step 1.5 skipped "
            f"(segments={n_in_seg} < threshold={min_segments_for_merge})"
        )
        summary_path = out_dir / f"{stem}_step1_5_summary.txt"
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write("STEP 1.5 – merge + simplify (SKIPPED)\n")
            f.write(f"  segments : {n_in_seg}\n")
            f.write(f"  threshold: {min_segments_for_merge}\n")
        return records, segs_in

    # --- build undirected segment list with metadata from parent path ---
    items = []  # dict: a, b, color, width, used
    for rec in records:
        for a, b in rec["segments"]:
            if dist(a, b) < 1e-12:
                continue
            items.append({
                "a": (float(a[0]), float(a[1])),
                "b": (float(b[0]), float(b[1])),
                "color": rec.get("color"),
                "width": rec.get("width"),
                "used": False,
            })

    def seg_dir(it):
        return _unit_dir(it["a"], it["b"])

    def same_style(u, v):
        return u["color"] == v["color"] and abs(float(u["width"]) - float(v["width"])) < 0.15

    def collinear_pair(u, v):
        du, dv = seg_dir(u), seg_dir(v)
        if abs(du[0] * dv[0] + du[1] * dv[1]) < collinear_dot_min:
            # try flipped
            if abs(du[0] * (-dv[0]) + du[1] * (-dv[1])) < collinear_dot_min:
                return False
        # lateral: endpoints of v near line of u
        ax, ay = u["a"]
        d = seg_dir(u)
        if d == (0.0, 0.0):
            return False

        def lat(p):
            return abs((p[0] - ax) * d[1] - (p[1] - ay) * d[0])

        return max(lat(v["a"]), lat(v["b"]), lat(u["a"]), lat(u["b"])) <= lateral_tol

    def end_gap(p, q):
        return dist(p, q)

    # Grid for neighbour search
    cell = max(endpoint_join, dash_gap_max, 2.0)
    grid = defaultdict(list)
    for i, it in enumerate(items):
        for p in (it["a"], it["b"]):
            key = (int(p[0] // cell), int(p[1] // cell))
            grid[key].append(i)

    def nearby_indices(it):
        seen = set()
        out = []
        for p in (it["a"], it["b"]):
            cx, cy = int(p[0] // cell), int(p[1] // cell)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for j in grid.get((cx + dx, cy + dy), []):
                        if j not in seen:
                            seen.add(j)
                            out.append(j)
        return out

    def try_attach(chain_pts, chain_style, cand):
        """Extend chain_pts (list of points) with cand if collinear join/dash."""
        if cand["used"]:
            return False
        if not same_style(chain_style, cand):
            return False
        # synthetic item for collinear test against first chain edge
        u = {
            "a": chain_pts[0],
            "b": chain_pts[-1] if len(chain_pts) > 1 else chain_pts[0],
            "color": chain_style["color"],
            "width": chain_style["width"],
        }
        # use last segment of chain for direction
        if len(chain_pts) >= 2:
            u = {"a": chain_pts[-2], "b": chain_pts[-1],
                 "color": chain_style["color"], "width": chain_style["width"]}
        if not collinear_pair(u, cand) and len(chain_pts) >= 2:
            # also test against first segment (grow backward)
            u2 = {"a": chain_pts[0], "b": chain_pts[1],
                  "color": chain_style["color"], "width": chain_style["width"]}
            if not collinear_pair(u2, cand):
                return False

        ca, cb = cand["a"], cand["b"]
        head, tail = chain_pts[0], chain_pts[-1]
        max_gap = max(endpoint_join, dash_gap_max)

        # match cand ends to chain ends
        options = [
            (end_gap(tail, ca), "tail", cb),  # append cb
            (end_gap(tail, cb), "tail", ca),
            (end_gap(head, ca), "head", cb),  # prepend cb
            (end_gap(head, cb), "head", ca),
        ]
        options.sort(key=lambda t: t[0])
        gap, which, other = options[0]
        if gap > max_gap:
            return False
        # collinear enough already checked loosely; accept
        if which == "tail":
            if dist(chain_pts[-1], other) > 1e-9:
                chain_pts.append(other)
        else:
            if dist(chain_pts[0], other) > 1e-9:
                chain_pts.insert(0, other)
        cand["used"] = True
        return True

    merged_polylines = []  # list of (points, color, width)
    for i, it in enumerate(items):
        if it["used"]:
            continue
        it["used"] = True
        pts = [it["a"], it["b"]]
        style = {"color": it["color"], "width": it["width"]}
        changed = True
        while changed:
            changed = False
            # search near head and tail
            probe = {
                "a": pts[0], "b": pts[-1],
                "color": style["color"], "width": style["width"],
                "used": False,
            }
            for j in nearby_indices(probe):
                if try_attach(pts, style, items[j]):
                    changed = True
        merged_polylines.append((pts, style["color"], style["width"]))

    def simplify_polyline(pts, dev):
        if len(pts) <= 2 or dev <= 0:
            return pts
        # iterative drop of near-collinear middle vertices
        out = [pts[0]]
        for i in range(1, len(pts) - 1):
            a, b, c = out[-1], pts[i], pts[i + 1]
            # distance from b to segment a-c
            ab = (c[0] - a[0], c[1] - a[1])
            L = math.hypot(ab[0], ab[1]) or 1.0
            cross = abs((b[0] - a[0]) * ab[1] - (b[1] - a[1]) * ab[0]) / L
            if cross > dev:
                out.append(pts[i])
        out.append(pts[-1])
        return out

    new_records = []
    all_segments = []
    for pi, (pts, color, width) in enumerate(merged_polylines):
        pts = simplify_polyline(pts, simplify_dev)
        if len(pts) < 2:
            continue
        segs = []
        for i in range(len(pts) - 1):
            if dist(pts[i], pts[i + 1]) > 1e-12:
                segs.append((pts[i], pts[i + 1]))
        if not segs:
            continue
        length = sum(dist(a, b) for a, b in segs)
        rec = {
            "path_id": pi,
            "color": color,
            "width": width,
            "segments": segs,
            "length": length,
            "style": (color,),
        }
        new_records.append(rec)
        all_segments.extend(segs)

    # --- summary ---
    summary_path = out_dir / f"{stem}_step1_5_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("STEP 1.5 – merge collinear/dash + simplify\n")
        f.write(f"  threshold (min segments): {min_segments_for_merge}\n")
        f.write(f"  endpoint_join           : {endpoint_join}\n")
        f.write(f"  dash_gap_max            : {dash_gap_max}\n")
        f.write(f"  collinear_dot_min       : {collinear_dot_min}\n")
        f.write(f"  lateral_tol             : {lateral_tol}\n")
        f.write(f"  simplify_dev            : {simplify_dev}\n")
        f.write(f"  paths in                : {n_in_path}\n")
        f.write(f"  segments in             : {n_in_seg}\n")
        f.write(f"  paths out               : {len(new_records)}\n")
        f.write(f"  segments out            : {len(all_segments)}\n")
        if n_in_seg:
            f.write(
                f"  segment reduction       : "
                f"{100.0 * (1.0 - len(all_segments) / n_in_seg):.1f}%\n"
            )
    print(f"Step 1.5 summary → {summary_path}")
    print(
        f"  merged segments {n_in_seg} → {len(all_segments)}  "
        f"paths {n_in_path} → {len(new_records)}"
    )

    # --- PNG ---
    png_path = out_dir / f"{stem}_step1_5_merged.png"
    bbox = segments_bbox(all_segments) if all_segments else (0, 0, 1, 1)
    # reuse step1-style colour plot
    page_rect_like = type("R", (), {})()
    page_rect_like.x0, page_rect_like.y0 = bbox[0], bbox[1]
    page_rect_like.x1, page_rect_like.y1 = bbox[2], bbox[3]
    _draw_segments_debug(
        all_segments,
        new_records,
        page_rect=page_rect_like,
        out_path=png_path,
        title=(
            f"STEP 1.5 – merged+simplified  "
            f"seg {n_in_seg}→{len(all_segments)}"
        ),
    )
    print(f"Step 1.5 image   → {png_path}")

    return new_records, all_segments

def step2_extend_to_first_hit(
    records,
    out_dir: Path,
    stem: str,
    max_extension: float = 15.0,
    hit_eps: float = 1e-5,
    past_hit: float = 0.05,
    max_rounds: int = 5,
    lateral_tol: float = 1.0,
):
    """
    Step 2 – close small gaps by growing path ends, without shooting past each other.

    Each path end that is still free looks forward along its last segment
    (up to max_extension) and takes the nearest of:
      • a crossing with another path's stroke
      • another path end sitting in a narrow tube ahead (dashed / almost collinear)
      • another free end whose own look-ahead meets this one (a corner)

    Two cases:

    1. Two ends see each other (A finds B and B finds A, they face one
       another, and they are close enough to reach).
       That is one join. Both ends are moved to the midpoint of the gap.
       Neither is allowed to keep growing onto the other's original line

    2. One end hits a stroke that is not looking back (a T).
       Only that end is grown to the hit, slightly past it so union can node.

    Repeat for a few rounds so C can meet A after A has moved.
    Ends that already joined are not grown again.
    """
    from shapely.geometry import LineString, Point

    def ray_ray_intersection(o1, d1, o2, d2):
        det = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(det) < 1e-12:
            return None
        ox, oy = o2[0] - o1[0], o2[1] - o1[1]
        t = (ox * d2[1] - oy * d2[0]) / det
        s = (ox * d1[1] - oy * d1[0]) / det
        if t <= hit_eps or s <= hit_eps:
            return None
        if t > max_extension or s > max_extension:
            return None
        return (t, s, (o1[0] + d1[0] * t, o1[1] + d1[1] * t))

    def tube_hit(origin, direction, point):
        vx = point[0] - origin[0]
        vy = point[1] - origin[1]
        t = vx * direction[0] + vy * direction[1]
        if t <= hit_eps or t > max_extension:
            return None
        lateral = abs(vx * direction[1] - vy * direction[0])
        if lateral > lateral_tol:
            return None
        return t

    def cell_key(x, y, cell):
        return (int(x // cell), int(y // cell))

    def nearby_keys(x, y, cell, radius_cells):
        cx, cy = int(x // cell), int(y // cell)
        return [(cx + dx, cy + dy)
                for dx in range(-radius_cells, radius_cells + 1)
                for dy in range(-radius_cells, radius_cells + 1)]

    def other_paths(cand, self_key):
        """Path indices this candidate connected to, excluding self."""
        if cand[0] in ("seg", "prox"):
            return {cand[4]}
        k1, k2 = cand[2], cand[4]
        return {k1[0], k2[0]} - {self_key[0]}

    work = [[list(s) for s in rec["segments"]] for rec in records]
    applied = set()
    n_seg = n_ray = n_prox = n_mutual = 0
    extension_lengths = []
    round_log = []
    hit_points = []

    cell = max(max_extension, 4.0)
    radius_cells = 1

    def set_terminal(key, pt):
        pi, is_start = key
        if not work[pi]:
            return
        if is_start:
            work[pi][0][0] = pt
        else:
            work[pi][-1][1] = pt

    for rnd in range(max_rounds):
        terminals = {}
        for pi, segs in enumerate(work):
            if not segs:
                continue
            a0, b0 = segs[0]
            d0 = _unit_dir(b0, a0)
            if d0 != (0.0, 0.0) and (pi, True) not in applied:
                terminals[(pi, True)] = (tuple(a0), d0)
            a1, b1 = segs[-1]
            d1 = _unit_dir(a1, b1)
            if d1 != (0.0, 0.0) and (pi, False) not in applied:
                terminals[(pi, False)] = (tuple(b1), d1)

        if not terminals:
            round_log.append(f"  round {rnd+1}: no free terminals")
            break

        seg_grid = defaultdict(list)
        for pi, segs in enumerate(work):
            for a, b in segs:
                if dist(a, b) <= 1e-12:
                    continue
                ls = LineString([a, b])
                x0, y0 = min(a[0], b[0]), min(a[1], b[1])
                x1, y1 = max(a[0], b[0]), max(a[1], b[1])
                for cx in range(int(x0 // cell), int(x1 // cell) + 1):
                    for cy in range(int(y0 // cell), int(y1 // cell) + 1):
                        seg_grid[(cx, cy)].append((pi, ls))

        term_grid = defaultdict(list)
        seen_term_pt = set()
        for pi, segs in enumerate(work):
            if not segs:
                continue
            for pt in (tuple(segs[0][0]), tuple(segs[-1][1])):
                sp = (pi, pt)
                if sp in seen_term_pt:
                    continue
                seen_term_pt.add(sp)
                term_grid[cell_key(pt[0], pt[1], cell)].append(sp)

        candidates = []

        for key, (origin, direction) in terminals.items():
            pi = key[0]
            tip = (
                origin[0] + direction[0] * max_extension,
                origin[1] + direction[1] * max_extension,
            )
            ray = LineString([origin, tip])
            rx0, ry0 = min(origin[0], tip[0]), min(origin[1], tip[1])
            rx1, ry1 = max(origin[0], tip[0]), max(origin[1], tip[1])
            cx0, cy0 = int(rx0 // cell), int(ry0 // cell)
            cx1, cy1 = int(rx1 // cell), int(ry1 // cell)

            best_t, best_pt, best_other = None, None, None
            tested_seg = set()
            for cx in range(cx0 - radius_cells, cx1 + radius_cells + 1):
                for cy in range(cy0 - radius_cells, cy1 + radius_cells + 1):
                    for other_pi, other_ls in seg_grid.get((cx, cy), []):
                        if other_pi == pi:
                            continue
                        sid = (other_pi, id(other_ls))
                        if sid in tested_seg:
                            continue
                        tested_seg.add(sid)
                        try:
                            inter = ray.intersection(other_ls)
                        except Exception:
                            continue
                        if inter.is_empty:
                            continue
                        points = []
                        if inter.geom_type == "Point":
                            points = [inter]
                        elif inter.geom_type == "MultiPoint":
                            points = list(inter.geoms)
                        elif inter.geom_type == "LineString":
                            # collinear overlap: nearest point on the overlap, not the far end
                            c = list(inter.coords)
                            points = [Point(c[0]), Point(c[-1])]
                        elif inter.geom_type == "GeometryCollection":
                            points = [g for g in inter.geoms if g.geom_type == "Point"]
                        for p in points:
                            t = dist(origin, (p.x, p.y))
                            if t <= hit_eps or t > max_extension:
                                continue
                            if (p.x - origin[0]) * direction[0] + (p.y - origin[1]) * direction[1] < 0:
                                continue
                            if best_t is None or t < best_t:
                                best_t = t
                                best_pt = (
                                    origin[0] + direction[0] * t,
                                    origin[1] + direction[1] * t,
                                )
                                best_other = other_pi
            if best_t is not None:
                candidates.append(("seg", best_t, key, best_pt, best_other))

            best_pt_t, best_pt_pt, best_pt_other = None, None, None
            tested_pt = set()
            for ck in nearby_keys(origin[0], origin[1], cell, radius_cells + 1):
                for other_pi, pt in term_grid.get(ck, []):
                    if other_pi == pi:
                        continue
                    if (other_pi, pt) in tested_pt:
                        continue
                    tested_pt.add((other_pi, pt))
                    t = tube_hit(origin, direction, pt)
                    if t is None:
                        continue
                    if best_pt_t is None or t < best_pt_t:
                        best_pt_t = t
                        best_pt_pt = (
                            origin[0] + direction[0] * t,
                            origin[1] + direction[1] * t,
                        )
                        best_pt_other = other_pi
            if best_pt_t is not None:
                candidates.append(("prox", best_pt_t, key, best_pt_pt, best_pt_other))

        keys = list(terminals.keys())
        seen = set()
        for i, k1 in enumerate(keys):
            o1, d1 = terminals[k1]
            near_keys = set(nearby_keys(o1[0], o1[1], cell, radius_cells + 1))
            for k2 in keys[i + 1:]:
                if k2[0] == k1[0]:
                    continue
                o2, d2 = terminals[k2]
                if cell_key(o2[0], o2[1], cell) not in near_keys:
                    if dist(o1, o2) > max_extension * 1.5:
                        continue
                hit = ray_ray_intersection(o1, d1, o2, d2)
                if hit is None:
                    continue
                t1, t2, p = hit
                pair = frozenset([k1, k2])
                if pair in seen:
                    continue
                seen.add(pair)
                candidates.append(("ray", min(t1, t2), k1, t1, k2, t2, p))

        best_for = {}
        has_geom = defaultdict(bool)
        for cand in candidates:
            if cand[0] == "seg":
                _, t, key, pt, _ = cand
                has_geom[key] = True
                if key not in best_for or t < best_for[key][0]:
                    best_for[key] = (t, cand)
            elif cand[0] == "ray":
                _, _, k1, t1, k2, t2, p = cand
                has_geom[k1] = True
                has_geom[k2] = True
                if k1 not in best_for or t1 < best_for[k1][0]:
                    best_for[k1] = (t1, cand)
                if k2 not in best_for or t2 < best_for[k2][0]:
                    best_for[k2] = (t2, cand)
        for cand in candidates:
            if cand[0] != "prox":
                continue
            _, t, key, pt, _ = cand
            if has_geom[key]:
                continue
            if key not in best_for or t < best_for[key][0]:
                best_for[key] = (t, cand)

        def find_partner(key, cand):
            o1, d1 = terminals[key]
            for opi in other_paths(cand, key):
                for st in (True, False):
                    k2 = (opi, st)
                    if k2 not in best_for or k2 == key:
                        continue
                    if key[0] not in other_paths(best_for[k2][1], k2):
                        continue
                    o2, d2 = terminals[k2]
                    if dist(o1, o2) > max_extension:
                        continue
                    # both must be looking toward each other
                    if (o2[0] - o1[0]) * d1[0] + (o2[1] - o1[1]) * d1[1] <= 0:
                        continue
                    if (o1[0] - o2[0]) * d2[0] + (o1[1] - o2[1]) * d2[1] <= 0:
                        continue
                    return k2
            return None

        applied_this_round = 0

        # ---- 1. mutual pairs: one point for both ----
        for key, (t, cand) in sorted(best_for.items(), key=lambda kv: kv[1][0]):
            if key in applied:
                continue
            partner = find_partner(key, cand)
            if partner is None or partner in applied:
                continue
            o1 = terminals[key][0]
            o2 = terminals[partner][0]
            mid = ((o1[0] + o2[0]) * 0.5, (o1[1] + o2[1]) * 0.5)
            set_terminal(key, mid)
            set_terminal(partner, mid)
            hit_points.append({"pt": mid, "path": key[0], "end": "start" if key[1] else "end"})
            hit_points.append({"pt": mid, "path": partner[0], "end": "start" if partner[1] else "end"})
            applied.add(key)
            applied.add(partner)
            applied_this_round += 1
            n_mutual += 1
            extension_lengths.append(dist(o1, mid))
            extension_lengths.append(dist(o2, mid))

        # ---- 2. leftover unpaired (true T onto someone else's stroke) ----
        for key, (t, cand) in sorted(best_for.items(), key=lambda kv: kv[1][0]):
            if key in applied:
                continue
            if cand[0] in ("seg", "prox"):
                _, t, k, pt, _ = cand
                if k in applied:
                    continue
                o, d = terminals[k]
                pt2 = (o[0] + d[0] * (t + past_hit), o[1] + d[1] * (t + past_hit))
                set_terminal(k, pt2)
                hit_points.append({"pt": tuple(pt2), "path": k[0], "end": "start" if k[1] else "end"})
                applied.add(k)
                applied_this_round += 1
                extension_lengths.append(t)
                if cand[0] == "seg":
                    n_seg += 1
                else:
                    n_prox += 1
            else:
                _, _, k1, t1, k2, t2, p = cand
                if k1 in applied or k2 in applied:
                    continue
                if best_for.get(k1, (None,))[1] is not cand:
                    continue
                if best_for.get(k2, (None,))[1] is not cand:
                    continue
                set_terminal(k1, p)
                set_terminal(k2, p)
                hit_points.append({"pt": tuple(p), "path": k1[0], "end": "start" if k1[1] else "end"})
                hit_points.append({"pt": tuple(p), "path": k2[0], "end": "start" if k2[1] else "end"})
                applied.add(k1)
                applied.add(k2)
                applied_this_round += 1
                n_ray += 1
                extension_lengths.append(t1)
                extension_lengths.append(t2)

        round_log.append(
            f"  round {rnd+1}: free={len(terminals)}  cand={len(candidates)}  "
            f"applied={applied_this_round}  mutual={n_mutual}"
        )
        if applied_this_round == 0:
            break

    extended_records = []
    all_segments = []
    for pi, rec in enumerate(records):
        segs = work[pi]
        new_segs = [(tuple(a), tuple(b)) for a, b in segs] if segs else []
        new_rec = dict(rec)
        new_rec["segments"] = new_segs
        new_rec["length"] = sum(dist(a, b) for a, b in new_segs) if new_segs else 0.0
        extended_records.append(new_rec)
        all_segments.extend(new_segs)

    summary_path = out_dir / f"{stem}_step2_summary.txt"
    bbox = segments_bbox(all_segments)
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("STEP 2 – nearest hit; mutual pairs meet at midpoint\n")
        f.write(f"  max_extension     : {max_extension}\n")
        f.write(f"  lateral_tol       : {lateral_tol}\n")
        f.write(f"  max_rounds        : {max_rounds}\n")
        f.write(f"  mutual pair joins : {n_mutual}\n")
        f.write(f"  segment-hit joins : {n_seg}\n")
        f.write(f"  ray–ray joins     : {n_ray}\n")
        f.write(f"  proximity joins   : {n_prox}\n")
        f.write(f"  terminals done    : {len(applied)}\n")
        for line in round_log:
            f.write(line + "\n")
        if extension_lengths:
            f.write(
                f"  hit distance      : min={min(extension_lengths):.2f}  "
                f"max={max(extension_lengths):.2f}  "
                f"mean={sum(extension_lengths)/len(extension_lengths):.2f}\n"
            )
        f.write(f"  segments total    : {len(all_segments)}\n")
        f.write(f"  bbox              : {bbox}\n")
    print(f"Step 2 summary → {summary_path}")

    png_path = out_dir / f"{stem}_step2_extended.png"
    _draw_step2_debug(
        original_records=records,
        extended_records=extended_records,
        page_bbox=bbox,
        out_path=png_path,
        extension=max_extension,
    )
    print(f"Step 2 image   → {png_path}")

    return extended_records, all_segments, applied, hit_points


def step3_snap_open_to_hits(
    records,
    applied,
    hit_points,
    out_dir: Path,
    stem: str,
    join_radius: float = 5.0,
    path_snap_radius: float = 1.0,
):
    """
    Step 3: resolve nearby hit points and open path terminals into
    common junctions.

    Hit points produced by Step 2 and currently open path terminals are
    treated as connection candidates. Candidates within `join_radius`
    are grouped together. For each group of two or more candidates:

      1. Compute the group's average position.
      2. Exclude all paths already represented by the group.
      3. If the average position is within `path_snap_radius` of another
         path, use the nearest point on that foreign path as the junction.
         The target may lie anywhere along the path, not necessarily at
         a terminal or vertex.
      4. Otherwise, use the group's average position as the junction.
      5. Move all participating hit/open terminals to the resulting
         junction.
    """
    from shapely.geometry import LineString, Point

    work = [[list(s) for s in rec["segments"]] for rec in records]

    def set_terminal(pi, is_start, pt):
        if not work[pi]:
            return
        if is_start:
            work[pi][0][0] = pt
        else:
            work[pi][-1][1] = pt

    def end_flag(s):
        return s == "start" or s is True

    def nearest_on_foreign_paths(pt, skip):
        """Nearest point on any path whose index is not in skip. Returns (dist, xy) or (None, None)."""
        p = Point(pt)
        best_d, best_xy = None, None
        for pi, segs in enumerate(work):
            if pi in skip:
                continue
            for a, b in segs:
                if dist(a, b) < 1e-12:
                    continue
                ls = LineString([tuple(a), tuple(b)])
                d = ls.distance(p)
                if best_d is not None and d >= best_d:
                    continue
                proj = ls.interpolate(ls.project(p))
                best_d = d
                best_xy = (proj.x, proj.y)
        return best_d, best_xy

    # --- nodes: every hit + every open terminal (no hit_cluster) ---
    nodes = []
    for h in hit_points:
        nodes.append({
            "kind": "hit",
            "pt": h["pt"],
            "members": [h],
        })

    for pi, segs in enumerate(work):
        if not segs:
            continue
        for is_start, pt in ((True, tuple(segs[0][0])), (False, tuple(segs[-1][1]))):
            if (pi, is_start) in applied:
                continue
            nodes.append({
                "kind": "open",
                "pt": pt,
                "pi": pi,
                "is_start": is_start,
            })

    parent = list(range(len(nodes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            if dist(nodes[i]["pt"], nodes[j]["pt"]) <= join_radius:
                union(i, j)

    groups = defaultdict(list)
    for i in range(len(nodes)):
        groups[find(i)].append(i)

    events = []
    n_snapped = 0
    n_path_snaps = 0

    for idxs in groups.values():
        if len(idxs) < 2:
            continue

        pts = [nodes[i]["pt"] for i in idxs]
        avg = (
            sum(p[0] for p in pts) / len(pts),
            sum(p[1] for p in pts) / len(pts),
        )

        skip = set()
        for i in idxs:
            nd = nodes[i]
            if nd["kind"] == "open":
                skip.add(nd["pi"])
            else:
                for m in nd["members"]:
                    skip.add(m["path"])

        d_path, on_path = nearest_on_foreign_paths(avg, skip)
        if d_path is not None and d_path <= path_snap_radius:
            target = on_path
            n_path_snaps += 1
            where = f"PATH_SNAP dist={d_path:.3f}"
        else:
            target = avg
            where = "AVG"

        events.append(
            f"GROUP size={len(idxs)}  {where}  "
            f"target=({target[0]:.3f},{target[1]:.3f})"
        )

        for i in idxs:
            nd = nodes[i]
            if nd["kind"] == "open":
                set_terminal(nd["pi"], nd["is_start"], target)
                n_snapped += 1
                events.append(
                    f"  SNAP open  path={nd['pi']}  "
                    f"end={'start' if nd['is_start'] else 'end'}"
                )
            else:
                for m in nd["members"]:
                    set_terminal(m["path"], end_flag(m["end"]), target)
                    n_snapped += 1
                events.append(
                    f"  SNAP hit  paths={[m['path'] for m in nd['members']]}"
                )

    out_records = []
    all_segments = []
    for pi, rec in enumerate(records):
        segs = work[pi]
        new_segs = [(tuple(a), tuple(b)) for a, b in segs] if segs else []
        new_rec = dict(rec)
        new_rec["segments"] = new_segs
        new_rec["length"] = sum(dist(a, b) for a, b in new_segs) if new_segs else 0.0
        out_records.append(new_rec)
        all_segments.extend(new_segs)

    n_open = sum(1 for nd in nodes if nd["kind"] == "open")
    summary_path = out_dir / f"{stem}_step3_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("STEP 3 – resolve nearby hit/open candidates into junctions\n")
        f.write(f"  join_radius      : {join_radius}\n")
        f.write(f"  path_snap_radius : {path_snap_radius}\n")
        f.write(f"  hit_points       : {len(hit_points)}\n")
        f.write(f"  open terminals   : {n_open}\n")
        f.write(f"  groups >=2       : {sum(1 for v in groups.values() if len(v)>=2)}\n")
        f.write(f"  path snaps       : {n_path_snaps}\n")
        f.write(f"  snaps            : {n_snapped}\n")
        f.write("\nEvents:\n")
        if events:
            for line in events:
                f.write(f"  {line}\n")
        else:
            f.write("  (none)\n")
    print(f"Step 3 summary → {summary_path}")

    png_path = out_dir / f"{stem}_step3_junctions.png"
    bbox = segments_bbox(all_segments)
    _draw_step2_debug(
        original_records=records,
        extended_records=out_records,
        page_bbox=bbox,
        out_path=png_path,
        extension=join_radius,
    )
    print(f"Step 3 image   → {png_path}")

    return out_records, all_segments

def step4_snap_and_union(
    records,
    out_dir: Path,
    stem: str,
    snap_tol: float = 0.05,
):
    """
    step 4: tiny endpoint snap (float-noise only) + unary_union noding.

    snap_tol ~ 0.01–0.1 is intentional: we are NOT bridging dash gaps here
    (extension already did that). We only collapse near-identical coordinates
    so GEOS does not leave hairline gaps that break polygonize.

    unary_union builds the planar arrangement: intersections become nodes,
    overlapping collinear pieces merge.

    Returns
    -------
    noded_geom : shapely geometry (often MultiLineString / GeometryCollection)
    noded_segments : list of ((x1,y1),(x2,y2)) extracted for plotting
    """
    from shapely.geometry import LineString, MultiLineString, Point
    from shapely.ops import unary_union

    # --- flat list of segments from records ---
    segs = []
    for rec in records:
        segs.extend(rec["segments"])

    if not segs:
        print("step 4: no segments")
        return None, []

    # --- tiny endpoint snap via coordinate quantisation ---
    # Group endpoints that fall in the same snap cell, replace by mean.
    def snap_key(p):
        return (round(p[0] / snap_tol), round(p[1] / snap_tol))

    buckets = defaultdict(list)
    for a, b in segs:
        buckets[snap_key(a)].append(a)
        buckets[snap_key(b)].append(b)

    rep = {}
    for k, pts in buckets.items():
        mx = sum(p[0] for p in pts) / len(pts)
        my = sum(p[1] for p in pts) / len(pts)
        rep[k] = (mx, my)

    snapped = []
    for a, b in segs:
        a2, b2 = rep[snap_key(a)], rep[snap_key(b)]
        if dist(a2, b2) > 1e-9:
            snapped.append((a2, b2))

    # --- unary_union (noding) ---
    lines = [LineString([a, b]) for a, b in snapped]
    noded = unary_union(MultiLineString(lines))

    # extract segments for debug plot
    noded_segments = []
    geoms = []
    if noded.is_empty:
        pass
    elif noded.geom_type == "LineString":
        geoms = [noded]
    elif noded.geom_type == "MultiLineString":
        geoms = list(noded.geoms)
    elif hasattr(noded, "geoms"):
        geoms = [g for g in noded.geoms if g.geom_type in ("LineString", "MultiLineString")]
        flat = []
        for g in geoms:
            if g.geom_type == "LineString":
                flat.append(g)
            else:
                flat.extend(g.geoms)
        geoms = flat

    for g in geoms:
        coords = list(g.coords)
        for i in range(len(coords) - 1):
            noded_segments.append((coords[i], coords[i + 1]))

    # --- summary ---
    summary_path = out_dir / f"{stem}_step4_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("step 4 – tiny snap + unary_union\n")
        f.write(f"  snap_tol           : {snap_tol}\n")
        f.write(f"  input segments     : {len(segs)}\n")
        f.write(f"  after snap         : {len(snapped)}\n")
        f.write(f"  noded geom type    : {noded.geom_type}\n")
        f.write(f"  noded pieces       : {len(geoms)}\n")
        f.write(f"  noded segments out : {len(noded_segments)}\n")
        if not noded.is_empty:
            f.write(f"  noded bounds       : {noded.bounds}\n")
            f.write(f"  noded length       : {noded.length:.1f}\n")
    print(f"step 4 summary → {summary_path}")

    # --- PNG ---
    png_path = out_dir / f"{stem}_step4_noded.png"
    _draw_noded_debug(noded_segments, noded.bounds if not noded.is_empty else (0, 0, 1, 1),
                      png_path, snap_tol)
    print(f"step 4 image   → {png_path}")

    return noded, noded_segments

def step5_polygonize(noded, out_dir: Path, stem: str, min_face_area: float = 400.0):
    """
    Step 5: turn noded linework into closed faces (Shapely polygonize).
    Each face is a dict with 'polygon', 'points', 'area', 'bbox'.
    """
    if noded is None or noded.is_empty:
        print("Step 5: empty noded geometry")
        return []

    raw = list(polygonize(noded))
    faces = []
    rejected = 0
    for poly in raw:
        if poly is None or poly.is_empty:
            rejected += 1
            continue
        if poly.geom_type != "Polygon":
            continue
        if poly.area < min_face_area:
            rejected += 1
            continue
        coords = list(poly.exterior.coords)
        faces.append({
            "polygon": poly,
            "points": coords[:-1],
            "area": float(poly.area),
            "bbox": poly.bounds,
            "perimeter": float(poly.length),
        })
    faces.sort(key=lambda f: f["area"], reverse=True)

    summary_path = out_dir / f"{stem}_step5_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("STEP 5 – polygonize\n")
        f.write(f"  raw faces     : {len(raw)}\n")
        f.write(f"  min_face_area : {min_face_area}\n")
        f.write(f"  kept          : {len(faces)}\n")
        f.write(f"  rejected      : {rejected}\n")
        for i, face in enumerate(faces[:30]):
            f.write(f"  [{i}] area={face['area']:.0f}  peri={face['perimeter']:.1f}  "
                    f"pts={len(face['points'])}  bbox={face['bbox']}\n")
        if len(faces) > 30:
            f.write(f"  … and {len(faces) - 30} more\n")
    print(f"Step 5 summary → {summary_path}")

    png_path = out_dir / f"{stem}_step5_faces.png"
    _draw_faces_debug(faces, png_path)
    print(f"Step 5 image   → {png_path}")
    return faces

def _seg_key(a, b, tol=0.5):
    """Order-independent quantized key for segment dedup / exclusion."""
    ax, ay = round(a[0] / tol), round(a[1] / tol)
    bx, by = round(b[0] / tol), round(b[1] / tol)
    if (ax, ay) <= (bx, by):
        return (ax, ay, bx, by)
    return (bx, by, ax, ay)


def collect_page_stroke_segments(page, min_seg_length: float = 0.5):
    """All stroked segments from a page-like object (e.g. lines layer)."""
    segs = []
    for path in page.get_drawings():
        color = path.get("color")
        width = float(path.get("width") or 0.0)
        if color is None and width <= 0:
            continue
        for a, b in path_to_segments(path, n_bezier=16):
            if dist(a, b) >= min_seg_length:
                segs.append((
                    (float(a[0]), float(a[1])),
                    (float(b[0]), float(b[1])),
                ))
    return segs


def special_line_segment_keys(lines, tol=0.5):
    """Keys for grain/fold shafts, arrows, and crossbars — not option candidates."""
    keys = set()
    for obj in lines or []:
        sh = obj.get("shaft") or {}
        for a, b in sh.get("segments") or []:
            keys.add(_seg_key(a, b, tol))
        for arr in obj.get("arrows") or []:
            for a, b in arr.get("segments") or []:
                keys.add(_seg_key(a, b, tol))
        for bar in obj.get("crossbars") or []:
            # crossbars may be runs with terminals or raw segments
            if isinstance(bar, dict) and "segments" in bar:
                for a, b in bar["segments"]:
                    keys.add(_seg_key(a, b, tol))
            elif isinstance(bar, dict) and "terminals" in bar:
                t = bar["terminals"]
                if len(t) >= 2:
                    keys.add(_seg_key(t[0], t[1], tol))
    return keys


def split_faces_with_lines_layer_options(
    faces,
    page_lines,
    special_lines,
    out_dir: Path,
    stem: str,
    min_face_area: float = 400.0,
    boundary_tol: float = 8.0,
    min_inside_frac: float = 0.5,
    min_rel_length: float = 0.12,
    snap_tol: float = 0.15,
):
    """
    Option B: non-grain/fold strokes on the lines layer that lie inside a face
    and meet the boundary at both ends split that face (like pattern-layer
    length options). Uses shapely.ops.split so mid-edge T-junctions work.
    """
    from shapely.geometry import LineString, Point
    from shapely.ops import unary_union, split as shp_split

    raw_segs = collect_page_stroke_segments(page_lines)
    used = special_line_segment_keys(special_lines)
    candidates = [s for s in raw_segs if _seg_key(s[0], s[1]) not in used]

    if not faces or not candidates:
        print("  step 5b: no faces or no candidate option segments")
        return faces

    def near_boundary(pt, poly, tol):
        return poly.exterior.distance(Point(pt[0], pt[1])) <= tol

    def poly_to_face(poly):
        coords = list(poly.exterior.coords)
        return {
            "polygon": poly,
            "points": coords[:-1],
            "area": float(poly.area),
            "bbox": poly.bounds,
            "perimeter": float(poly.length),
        }

    out_faces = []
    n_split = 0
    events = []
    n_fail_len = n_fail_inside = n_fail_boundary = n_pass = 0

    for fi, face in enumerate(faces):
        poly = face["polygon"]
        if poly is None or poly.is_empty or poly.geom_type != "Polygon":
            out_faces.append(face)
            continue

        bw = float(poly.bounds[2] - poly.bounds[0])
        bh = float(poly.bounds[3] - poly.bounds[1])
        # Short side — length options often span width of a tall piece
        min_len = max(5.0, min_rel_length * min(bw, bh))

        opts = []
        for a, b in candidates:
            ls = LineString([a, b])
            if ls.length < min_len:
                n_fail_len += 1
                continue
            try:
                inter = ls.intersection(poly)
            except Exception:
                n_fail_inside += 1
                continue
            if inter.is_empty:
                n_fail_inside += 1
                continue
            inside_len = float(getattr(inter, "length", 0.0) or 0.0)
            if inside_len < min_len * 0.5:
                n_fail_inside += 1
                continue

            # Ends of the *part inside the face* must lie on the outline
            inter_ends = []
            if inter.geom_type == "LineString":
                c = list(inter.coords)
                if len(c) >= 2:
                    inter_ends = [c[0], c[-1]]
            elif inter.geom_type == "MultiLineString":
                for g in inter.geoms:
                    c = list(g.coords)
                    if len(c) >= 2:
                        inter_ends.extend([c[0], c[-1]])

            if len(inter_ends) < 2:
                n_fail_inside += 1
                continue

            # Use the two farthest ends of the intersection as the chord
            # (handles MultiLineString debris)
            best_a, best_b = inter_ends[0], inter_ends[-1]
            best_d = dist(best_a, best_b)
            for i in range(len(inter_ends)):
                for j in range(i + 1, len(inter_ends)):
                    d = dist(inter_ends[i], inter_ends[j])
                    if d > best_d:
                        best_d = d
                        best_a, best_b = inter_ends[i], inter_ends[j]

            if best_d < min_len * 0.5:
                n_fail_inside += 1
                continue

            if not (
                near_boundary(best_a, poly, boundary_tol)
                and near_boundary(best_b, poly, boundary_tol)
            ):
                n_fail_boundary += 1
                continue

            opts.append((best_a, best_b))
            n_pass += 1

        if not opts:
            out_faces.append(face)
            continue

        # Extend slightly past the boundary so the cut fully crosses the face
        cut_lines = []
        pad = max(boundary_tol, 1.0)
        for a, b in opts:
            dx, dy = b[0] - a[0], b[1] - a[1]
            L = math.hypot(dx, dy) or 1.0
            ux, uy = dx / L, dy / L
            a2 = (a[0] - ux * pad, a[1] - uy * pad)
            b2 = (b[0] + ux * pad, b[1] + uy * pad)
            cut_lines.append(LineString([a2, b2]))

        try:
            cutter = (
                cut_lines[0] if len(cut_lines) == 1 else unary_union(cut_lines)
            )
            parts = shp_split(poly, cutter)
        except Exception as e:
            events.append(f"face[{fi}] split failed: {e}")
            out_faces.append(face)
            continue

        sub = []
        for p in parts.geoms:
            if p.geom_type != "Polygon" or p.is_empty:
                continue
            if p.area < min_face_area:
                continue
            sub.append(poly_to_face(p))

        if len(sub) >= 2:
            out_faces.extend(sub)
            n_split += 1
            events.append(
                f"face[{fi}] area={face['area']:.0f} → {len(sub)} subfaces "
                f"(opts={len(opts)})"
            )
        else:
            out_faces.append(face)
            events.append(
                f"face[{fi}] opts={len(opts)} but split yielded {len(sub)} part(s)"
            )

    out_faces.sort(key=lambda f: f["area"], reverse=True)

    summary_path = out_dir / f"{stem}_step5b_options_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("STEP 5b – split faces by lines-layer length options\n")
        f.write(f"  candidate segs (non grain/fold): {len(candidates)}\n")
        f.write(f"  faces in                     : {len(faces)}\n")
        f.write(f"  faces out                    : {len(out_faces)}\n")
        f.write(f"  faces split                  : {n_split}\n")
        f.write(f"  boundary_tol                 : {boundary_tol}\n")
        f.write(f"  min_inside_frac              : {min_inside_frac}\n")
        f.write(f"  min_rel_length               : {min_rel_length}\n")
        f.write(f"  reject length                : {n_fail_len}\n")
        f.write(f"  reject inside                : {n_fail_inside}\n")
        f.write(f"  reject boundary              : {n_fail_boundary}\n")
        f.write(f"  opts accepted                : {n_pass}\n")
        for line in events:
            f.write(f"  {line}\n")
    print(f"Step 5b summary → {summary_path}")
    print(
        f"  faces {len(faces)} → {len(out_faces)}  (split {n_split} face(s))"
    )

    png_path = out_dir / f"{stem}_step5b_faces.png"
    _draw_faces_debug(out_faces, png_path)
    print(f"Step 5b image   → {png_path}")

    return out_faces

def step_write_selected(selected, out_dir: Path, stem: str):
    import json
    fabrics = selected.get("fabrics", []) if isinstance(selected, dict) else []

    summary_path = out_dir / f"{stem}_selected_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("SELECTED – fabrics and combined outlines\n")
        f.write(f"  fabrics : {len(fabrics)}\n\n")
        for fi, fab in enumerate(fabrics):
            pieces = fab.get("pieces") or []
            f.write(
                f"FABRIC {fi}  name={fab['name']}  "
                f"width={fab['width']} {fab.get('width_unit', 'cm')}  "
                f"directional={fab['directional']}\n"
            )
            f.write(f"  pieces : {len(pieces)}\n")
            for i, p in enumerate(pieces):
                f.write(
                    f"  [{i + 1}] copies={p.get('copies', 1)}  area={p.get('area', 0):.0f}  "
                    f"peri={p.get('perimeter', 0):.1f}  "
                    f"faces={p.get('selected_faces')}  pts={len(p.get('points') or [])}  "
                    f"bbox={p.get('bbox')}\n"
                )
                piece_lines = p.get("lines") or []
                f.write(f"      lines : {len(piece_lines)}\n")
                for ln in piece_lines:
                    f.write(
                        f"        {ln['type']}  angle={ln['angle_deg']:.1f}  "
                        f"dir={ln['direction']}  length={ln['length']:.1f}  "
                        f"endpoints={ln['endpoints']}\n"
                    )                    
                f.write(f"      segments ({len(p.get('segments') or [])}):\n")
                for s in p.get("segments") or []:
                    f.write(f"        {s[0]} -> {s[1]}\n")
            f.write("\n")
    print(f"SELECTED summary → {summary_path}")

    payload = []
    for fab in fabrics:
        pieces_out = []
        for i, p in enumerate(fab.get("pieces") or []):
            pieces_out.append({
                "index": i,
                "source_piece": p.get("source_piece"),
                "copies": int(p.get("copies") or 1),
                "lines": p.get("lines") or [],
                "folded": bool(p.get("folded")),
                "fold_axes": p.get("fold_axes") or [],
                "area": p.get("area"),
                "perimeter": p.get("perimeter"),
                "bbox": [float(x) for x in (p.get("bbox") or ())],
                "selected_faces": p.get("selected_faces") or [],
                "points": [[float(x), float(y)] for x, y in (p.get("points") or [])],
                "up_angle_deg": p.get("up_angle_deg"),
                "up_source": p.get("up_source"),
                "up_confidence": p.get("up_confidence", 0.0),
                "up_flipped": bool(p.get("up_flipped", False)),
                "detected_text": p.get("detected_text") or [],
                "identity_labels": p.get("identity_labels") or [],
            })
        payload.append({
            "name": fab["name"],
            "width": fab["width"],
            "width_unit": fab.get("width_unit", "cm"),
            "directional": fab["directional"],
            "pieces": pieces_out,
        })
    json_path = out_dir / f"{stem}_selected.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "fabrics": payload,
            },
            f,
            indent=2,
        )
    print(f"SELECTED json    → {json_path}")

    for fab in fabrics:
        pieces = fab.get("pieces") or []
        if not pieces:
            continue
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in fab["name"])
        png_path = out_dir / f"{stem}_selected_{safe or 'fabric'}.png"
        _draw_selected_debug(pieces, png_path, title=f"SELECTED – {fab['name']}")
        print(f"SELECTED image   → {png_path}")


def group_faces_into_pieces(
    faces,
    min_shared_edge: float = 1.0,
    parallel_dot_min: float = 0.98,
    max_lateral: float = 1.5,
):
    """
    Faces belong to the same pattern piece if they either:
      1) share a real boundary edge (Shapely touches + intersection length), or
      2) have long nearly-collinear, nearly-coincident exterior edges
         (e.g. an external rectangle strip drawn along an outline edge).

    Returns faces_per_piece: list of (piece_idx, [face, ...]) for FaceSelector.
    """
    n = len(faces)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    def exterior_edges(poly):
        if poly is None or poly.is_empty:
            return []
        if poly.geom_type == "MultiPolygon":
            poly = max(poly.geoms, key=lambda g: g.area)
        if poly.geom_type != "Polygon":
            return []
        coords = list(poly.exterior.coords)
        edges = []
        for k in range(len(coords) - 1):
            a, b = coords[k], coords[k + 1]
            if dist(a, b) < 1e-12:
                continue
            edges.append((a, b))
        return edges

    def collinear_overlap_len(a1, a2, b1, b2):
        """
        Length of projection overlap of segment b onto segment a's line,
        if the segments are nearly parallel and within max_lateral.
        Otherwise 0.
        """
        ax, ay = a2[0] - a1[0], a2[1] - a1[1]
        a_len = math.hypot(ax, ay)
        if a_len < 1e-12:
            return 0.0
        aux, auy = ax / a_len, ay / a_len

        bx, by = b2[0] - b1[0], b2[1] - b1[1]
        b_len = math.hypot(bx, by)
        if b_len < 1e-12:
            return 0.0
        bux, buy = bx / b_len, by / b_len

        if abs(aux * bux + auy * buy) < parallel_dot_min:
            return 0.0

        # Lateral distance: both endpoints of b from line of a
        def lat(p):
            return abs((p[0] - a1[0]) * auy - (p[1] - a1[1]) * aux)

        if max(lat(b1), lat(b2)) > max_lateral:
            return 0.0

        # 1D positions along a's direction
        def t(p):
            return (p[0] - a1[0]) * aux + (p[1] - a1[1]) * auy

        ta1, ta2 = 0.0, a_len
        tb1, tb2 = t(b1), t(b2)
        lo = max(min(ta1, ta2), min(tb1, tb2))
        hi = min(max(ta1, ta2), max(tb1, tb2))
        return max(0.0, hi - lo)

    def collinear_shared_length(poly_a, poly_b):
        edges_a = exterior_edges(poly_a)
        edges_b = exterior_edges(poly_b)
        best = 0.0
        for a1, a2 in edges_a:
            for b1, b2 in edges_b:
                best = max(best, collinear_overlap_len(a1, a2, b1, b2))
        return best

    for i in range(n):
        for j in range(i + 1, n):
            gi = faces[i]["polygon"]
            gj = faces[j]["polygon"]

            # 1) Classic topological share
            shared = 0.0
            try:
                if gi.touches(gj):
                    inter = gi.intersection(gj)
                    shared = float(getattr(inter, "length", 0.0) or 0.0)
            except Exception:
                shared = 0.0

            if shared >= min_shared_edge:
                union(i, j)
                continue

            # 2) Near-collinear full-side overlap (external strip on outline edge)
            try:
                col = collinear_shared_length(gi, gj)
            except Exception:
                col = 0.0
            if col >= min_shared_edge:
                union(i, j)

    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)

    faces_per_piece = []
    for pi, idxs in enumerate(
        sorted(groups.values(), key=lambda ix: -sum(faces[k]["area"] for k in ix))
    ):
        faces_per_piece.append((pi, [faces[k] for k in idxs]))
    return faces_per_piece

def _draw_lines_debug(page, lines, out_path: Path, assembled=None):
    """Same canvas style as _draw_step2_debug / _draw_faces_debug."""
    if assembled is not None:
        r = assembled["global_rect"]
        x0, y0, x1, y1 = r.x0, r.y0, r.x1, r.y1
        grid = assembled.get("grid")
        tile_w = assembled.get("tile_w")
        tile_h = assembled.get("tile_h")
    else:
        r = page.rect
        x0, y0, x1, y1 = r.x0, r.y0, r.x1, r.y1
        grid = tile_w = tile_h = None

    w, h = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    fig, ax = plt.subplots(figsize=(14, max(6.0, 14 * h / w)))
    ax.set_xlim(x0 - 20, x1 + 20)
    ax.set_ylim(y1 + 20, y0 - 20)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("LINES – grain (red) / fold (purple)", fontsize=11)

    if grid is not None and tile_w and tile_h:
        cols, rows = grid
        for rr in range(rows + 1):
            ax.axhline(rr * tile_h, color="0.90", linewidth=0.5, zorder=0)
        for cc in range(cols + 1):
            ax.axvline(cc * tile_w, color="0.90", linewidth=0.5, zorder=0)

    # faint context: every drawing on the page
    ctx = []
    for path in page.get_drawings():
        ctx.extend(path_to_segments(path))
    if ctx:
        ax.add_collection(LineCollection(
            ctx, colors=["0.82"], linewidths=0.5, alpha=0.8, zorder=1
        ))

    for i, obj in enumerate(lines):
        color = "red" if obj["type"] == "grain" else "purple"
        segs = obj.get("all_segments") or obj["shaft"]["segments"]
        if segs:
            ax.add_collection(LineCollection(
                segs, colors=[color], linewidths=2.0, alpha=0.95, zorder=3
            ))
        for ep in obj["shaft"]["endpoints"]:
            ax.plot(ep[0], ep[1], "o", color="orange", markersize=5, zorder=4)
        ax.text(
            obj["shaft"]["endpoints"][0][0],
            obj["shaft"]["endpoints"][0][1],
            f"{i}:{obj['type'][0].upper()}",
            color=color, fontsize=8, fontweight="bold",
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1),
            zorder=5,
        )

    n_grain = sum(1 for o in lines if o["type"] == "grain")
    n_fold = sum(1 for o in lines if o["type"] == "fold")
    ax.text(
        0.01, 0.99,
        f"grain={n_grain}  fold={n_fold}",
        transform=ax.transAxes, fontsize=9, va="top",
        bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=3),
        zorder=10,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close()

def _draw_faces_debug(faces, out_path: Path):
    if not faces:
        return
    xs0, ys0, xs1, ys1 = zip(*[f["bbox"] for f in faces])
    x0, y0, x1, y1 = min(xs0), min(ys0), max(xs1), max(ys1)
    w, h = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    fig, ax = plt.subplots(figsize=(14, max(6.0, 14 * h / w)))
    ax.set_xlim(x0 - 20, x1 + 20)
    ax.set_ylim(y1 + 20, y0 - 20)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("STEP 5 – polygonize faces", fontsize=11)
    try:
        cmap = mpl.colormaps["tab20"]
    except (AttributeError, KeyError):
        cmap = plt.cm.get_cmap("tab20")
    for i, face in enumerate(faces):
        ax.add_patch(MplPolygon(
            face["points"], closed=True,
            facecolor=cmap(i % 20), edgecolor="0.2",
            linewidth=0.6, alpha=0.55,
        ))
    ax.text(0.01, 0.99, f"faces={len(faces)}", transform=ax.transAxes,
            fontsize=9, va="top",
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=3))
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()

def _draw_segments_debug(all_segments, records, page_rect, out_path: Path, title: str):
    """Draw every path in a cycling colour for visual inspection."""
    x0, y0, x1, y1 = page_rect.x0, page_rect.y0, page_rect.x1, page_rect.y1
    w = max(x1 - x0, 1.0)
    h = max(y1 - y0, 1.0)
    fig_w = 14
    fig_h = max(6.0, fig_w * h / w)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(x0 - 10, x1 + 10)
    ax.set_ylim(y1 + 10, y0 - 10)  # PDF y-down
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=11)

    try:
        cmap = plt.colormaps["tab20"]
    except (AttributeError, KeyError):
        cmap = plt.cm.get_cmap("tab20")

    for i, rec in enumerate(records):
        segs = rec["segments"]
        if not segs:
            continue
        lc = LineCollection(segs, colors=[cmap(i % 20)], linewidths=1.2, alpha=0.9)
        ax.add_collection(lc)

    ax.text(
        0.01, 0.99,
        f"segments={len(all_segments)}  paths={len(records)}",
        transform=ax.transAxes,
        fontsize=9,
        va="top",
        bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=3),
    )

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def _draw_step2_debug(original_records, extended_records, page_bbox, out_path, extension):
    """
    Overlay:
      - original segments in light grey
      - extended segments in tab20 colours
    so you can see exactly what the extension added.
    """
    x0, y0, x1, y1 = page_bbox
    # pad a bit more because ends grew
    pad = max(extension * 2, 20.0)
    w = max(x1 - x0, 1.0)
    h = max(y1 - y0, 1.0)
    fig_w = 14
    fig_h = max(6.0, fig_w * h / w)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(x0 - pad, x1 + pad)
    ax.set_ylim(y1 + pad, y0 - pad)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"STEP 2 – extend to first hit (max={extension})", fontsize=11)

    # originals in grey
    orig_segs = [s for r in original_records for s in r["segments"]]
    if orig_segs:
        lc = LineCollection(orig_segs, colors=["0.75"], linewidths=0.8, alpha=0.7, zorder=1)
        ax.add_collection(lc)

    try:
        cmap = plt.colormaps["tab20"]
    except (AttributeError, KeyError):
        cmap = plt.cm.get_cmap("tab20")

    for i, rec in enumerate(extended_records):
        segs = rec["segments"]
        if not segs:
            continue
        lc = LineCollection(segs, colors=[cmap(i % 20)], linewidths=1.3, alpha=0.95, zorder=2)
        ax.add_collection(lc)

    ax.text(
        0.01, 0.99,
        f"grey=original  colour=extended  max_extension={extension}",
        transform=ax.transAxes, fontsize=9, va="top",
        bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=3),
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()

def _draw_noded_debug(noded_segments, bounds, out_path, snap_tol):
    """Single-colour plot of the noded linework."""
    x0, y0, x1, y1 = bounds
    pad = 20.0
    w = max(x1 - x0, 1.0)
    h = max(y1 - y0, 1.0)
    fig_w = 14
    fig_h = max(6.0, fig_w * h / w)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(x0 - pad, x1 + pad)
    ax.set_ylim(y1 + pad, y0 - pad)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"step 4 – snap({snap_tol}) + unary_union", fontsize=11)

    if noded_segments:
        lc = LineCollection(noded_segments, colors=["0.15"], linewidths=1.0, alpha=0.9)
        ax.add_collection(lc)

        # degree of each snapped node
        q = 3  # round to 0.001
        deg = defaultdict(int)
        pos = {}
        for a, b in noded_segments:
            if dist(a, b) < 1e-12:
                continue
            ka = (round(a[0], q), round(a[1], q))
            kb = (round(b[0], q), round(b[1], q))
            deg[ka] += 1
            deg[kb] += 1
            pos[ka] = a
            pos[kb] = b

        d1 = [pos[k] for k, d in deg.items() if d == 1]
        d3 = [pos[k] for k, d in deg.items() if d >= 3]
        # degree-2 vertices omitted on purpose (just samples along a stroke)

        if d1:
            xs, ys = zip(*d1)
            ax.scatter(xs, ys, s=28, c="red", zorder=6, linewidths=0, label="dangle (deg 1)")
        if d3:
            xs, ys = zip(*d3)
            ax.scatter(xs, ys, s=22, c="lime", zorder=6, linewidths=0.3,
                       edgecolors="black", label="junction (deg 3+)")

        node_count = len(deg)
        n_dangle = len(d1)
        n_junc = len(d3)
    else:
        node_count = n_dangle = n_junc = 0

    ax.text(
        0.01, 0.99,
        f"noded segments={len(noded_segments)}  nodes={node_count}  snap_tol={snap_tol}",
        transform=ax.transAxes, fontsize=9, va="top",
        bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=3),
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def _draw_selected_debug(selected, out_path: Path, title="SELECTED – combined outlines"):
    """
    Draw final cut outlines side-by-side (not sheet coordinates),
    so fold-expanded pieces do not overlap in the PNG.
    """
    if not selected:
        return

    from shapely.geometry import Polygon
    from shapely.affinity import translate

    gap = 40.0
    cursor_x = 0.0
    row_y = 0.0
    row_h = 0.0
    max_row_w = 0.0
    drawn = []  # (segments, label)

    for i, p in enumerate(selected):
        pts = p.get("points") or []
        if len(pts) < 3:
            segs = p.get("segments") or []
            if not segs:
                continue
            # fallback: build ring from segments if points missing
            try:
                pts = [segs[0][0]] + [s[1] for s in segs]
            except Exception:
                continue

        poly = Polygon([(float(x), float(y)) for x, y in pts])
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty:
            continue
        if poly.geom_type == "MultiPolygon":
            poly = max(poly.geoms, key=lambda g: g.area)
        if poly.geom_type != "Polygon":
            continue

        minx, miny, maxx, maxy = poly.bounds
        w = maxx - minx
        h = maxy - miny
        if cursor_x > 0 and cursor_x + w > 5000:
            row_y += row_h + gap
            cursor_x = 0.0
            row_h = 0.0

        moved = translate(poly, xoff=cursor_x - minx, yoff=row_y - miny)
        coords = list(moved.exterior.coords)
        segs = [(coords[j], coords[j + 1]) for j in range(len(coords) - 1)]
        copies = int(p.get("copies") or 1)
        label = f"{i + 1}  x{copies}"
        if p.get("folded"):
            label += "  fold"
        cx, cy = label_point_inside(moved, tolerance=5.0)

        dx = cursor_x - minx
        dy = row_y - miny
        axes = []
        for ax in (p.get("fold_axes") or []):
            if len(ax) >= 4:
                axes.append([
                    float(ax[0]) + dx, float(ax[1]) + dy,
                    float(ax[2]) + dx, float(ax[3]) + dy,
                ])

        drawn.append((segs, label, cx, cy, axes))
        cursor_x += w + gap
        row_h = max(row_h, h)
        max_row_w = max(max_row_w, cursor_x)

    if not drawn:
        return

    x0, y0 = -20.0, -20.0
    x1 = max_row_w + 20.0
    y1 = row_y + row_h + 20.0
    w = max(x1 - x0, 1.0)
    h = max(y1 - y0, 1.0)

    fig, ax = plt.subplots(figsize=(14, max(6.0, 14 * h / w)))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)  # PDF-style y-down
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=11)

    fill = "#4c78a8"
    for segs, label, cx, cy, axes in drawn:
        ring = [segs[0][0]] + [s[1] for s in segs]
        ax.fill(
            [q[0] for q in ring],
            [q[1] for q in ring],
            facecolor=fill,
            edgecolor="black",
            alpha=0.55,
            linewidth=1.2,
            zorder=3,
        )
        for x1, y1, x2, y2 in axes:
            ax.plot(
                [x1, x2], [y1, y2],
                color="#9b59b6",
                linestyle="--",
                linewidth=1.5,
                zorder=4,
            )
        ax.text(cx, cy, label, ha="center", va="center", fontsize=8, color="black", zorder=5)

    ax.text(
        0.01, 0.99, f"pieces={len(drawn)}",
        transform=ax.transAxes, fontsize=9, va="top",
        bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=3),
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close()

# ------------------------------------------------------------------
# INTERACTIVE FACE SELECTOR  (v2 – faster, per-piece colours, start selected)
# ------------------------------------------------------------------

class FaceSelector:
    def __init__(self, page, faces_per_piece, assembled=None,
                 title="Select faces – click to toggle"):
        self.faces_per_piece = faces_per_piece
        self.done = False
        self.cancelled = False

        # Flatten
        self.flat_faces = []          # (piece_idx, face_idx, face_dict)
        for pi, faces in faces_per_piece:
            for fi, face in enumerate(faces):
                self.flat_faces.append((pi, fi, face))

        # Start with EVERYTHING selected
        self.selected = {(pi, fi) for pi, fi, _ in self.flat_faces}

        # One stable colour per pattern piece
        n_pieces = max((pi for pi, _, _ in self.flat_faces), default=0) + 1
        try:
            # Matplotlib ≥ 3.7
            cmap = mpl.colormaps["tab20"]
        except (AttributeError, KeyError):
            # Fallback for older versions
            cmap = plt.cm.get_cmap("tab20")

        self.piece_colors = {pi: cmap(pi % 20) for pi in range(max(n_pieces, 1))}
        # ---- figure ----
        if assembled is not None:
            global_rect = assembled["global_rect"]
            fig_w = 16
            fig_h = max(8.0, fig_w * global_rect.height / max(global_rect.width, 1.0))
            self.fig, self.ax = plt.subplots(figsize=(fig_w, fig_h))
            self.ax.set_xlim(global_rect.x0 - 10, global_rect.x1 + 10)
            self.ax.set_ylim(global_rect.y1 + 10, global_rect.y0 - 10)
        else:
            page_rect = page.rect
            self.fig, self.ax = plt.subplots(
                figsize=(12, 12 * page_rect.height / page_rect.width)
            )
            self.ax.set_xlim(page_rect.x0, page_rect.x1)
            self.ax.set_ylim(page_rect.y1, page_rect.y0)

            pix = page.get_pixmap(matrix=fitz.Matrix(1.2, 1.2), alpha=False)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                pix.height, pix.width, 3
            )
            self.ax.imshow(
                img,
                extent=[page_rect.x0, page_rect.x1, page_rect.y1, page_rect.y0],
                alpha=0.35,
                zorder=0,
            )

        self.ax.set_aspect("equal")
        self.ax.axis("off")

        # Title higher up and smaller so it doesn’t cover content
        self.ax.set_title(title, pad=2, fontsize=11)

        # Create patches ONCE
        self.patches = {}          # (pi, fi) → MplPolygon
        self.labels  = {}          # (pi, fi) → text artist

        # artists that show the combined outline of each piece
        self.combined_outlines = {}   # piece_idx → LineCollection or list of plots    

        for pi, fi, face in self.flat_faces:
            color = self.piece_colors[pi]

            poly = MplPolygon(
                face["points"],
                closed=True,
                facecolor=color,
                edgecolor="0.45",      # same as _update_face_style
                linewidth=0.7,         # same as selected state
                alpha=0.62,            # same as selected state
                zorder=3,
                picker=False,
            )
            self.ax.add_patch(poly)
            self.patches[(pi, fi)] = poly

            # # label
            # cx = sum(p[0] for p in face["points"]) / len(face["points"])
            # cy = sum(p[1] for p in face["points"]) / len(face["points"])
            # txt = self.ax.text(
            #     cx, cy, f"{pi}.{fi}",
            #     color="black", fontsize=8, fontweight="bold",
            #     ha="center", va="center",
            #     bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1),
            #     zorder=5,
            # )
            # self.labels[(pi, fi)] = txt

        # Make sure every face starts with the correct visual style
        for pi, fi, _ in self.flat_faces:
            self._update_face_style(pi, fi)

        # Then draw the combined outlines
        self._update_all_combined_outlines()

        # Status bar – placed very high and compact
        self.status = self.ax.text(
            0.01, 0.995,
            self._status_text(),
            transform=self.ax.transAxes,
            fontsize=9,
            verticalalignment="top",
            horizontalalignment="left",
            bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=3),
            zorder=10,
        )

        # events
        self.cid_click = self.fig.canvas.mpl_connect(
            "button_press_event", self._on_click
        )
        self.cid_key = self.fig.canvas.mpl_connect(
            "key_press_event", self._on_key
        )

        # Make layout tighter
        self.fig.tight_layout(pad=0.4)
        self.fig.subplots_adjust(top=0.96)   # push title up

    def _update_all_combined_outlines(self):
        piece_ids = {pi for pi, _, _ in self.flat_faces}
        for pi in piece_ids:
            self._update_combined_outline(pi)

    def _compute_combined_polygon(self, piece_idx):
        """Return the unary union of all currently selected faces of this piece."""
        from shapely.ops import unary_union
        polys = []
        for pi, fi, face in self.flat_faces:
            if pi == piece_idx and (pi, fi) in self.selected:
                polys.append(face["polygon"])
        if not polys:
            return None
        try:
            u = unary_union(polys)
            if u.is_empty:
                return None
            if u.geom_type == "MultiPolygon":
                # take the largest part (usually there is only one)
                u = max(u.geoms, key=lambda g: g.area)
            return u if u.geom_type == "Polygon" else None
        except Exception:
            return None
        
    def _update_combined_outline(self, piece_idx):
        """Strong, unmistakable main outline."""
        # remove previous
        if piece_idx in self.combined_outlines:
            arts = self.combined_outlines[piece_idx]
            if not isinstance(arts, (list, tuple)):
                arts = [arts]
            for a in arts:
                a.remove()
            del self.combined_outlines[piece_idx]

        poly = self._compute_combined_polygon(piece_idx)
        if poly is None or poly.exterior is None:
            return

        coords = list(poly.exterior.coords)
        xs, ys = zip(*coords)

        # soft glow underneath
        glow, = self.ax.plot(
            xs, ys,
            color="white",
            linewidth=7.0,
            solid_capstyle="round",
            solid_joinstyle="round",
            alpha=0.45,
            zorder=6,
        )
        # crisp dark core on top
        core, = self.ax.plot(
            xs, ys,
            color="black",
            linewidth=3.0,
            solid_capstyle="round",
            solid_joinstyle="round",
            alpha=0.95,
            zorder=7,
        )
        self.combined_outlines[piece_idx] = [glow, core]


    def _status_text(self):
        n = len(self.selected)
        total = len(self.flat_faces)
        return (f"Selected: {n}/{total}   "
                f"click=toggle   Enter/d=done   a=all   c=clear   Esc=cancel")

    def _update_face_style(self, pi, fi):
        """Face edges stay subtle."""
        poly = self.patches[(pi, fi)]
        is_sel = (pi, fi) in self.selected
        color = self.piece_colors[pi]

        poly.set_facecolor(color)
        poly.set_edgecolor("0.45")          # medium-light grey
        poly.set_linewidth(0.7 if is_sel else 0.5)
        poly.set_alpha(0.62 if is_sel else 0.18)
        poly.set_zorder(3 if is_sel else 2)

    def _on_click(self, event):
        if event.inaxes != self.ax or event.button != 1:
            return
        x, y = event.xdata, event.ydata
        if x is None or y is None:
            return

        pt = Point(x, y)
        for pi, fi, face in reversed(self.flat_faces):
            if face["polygon"].contains(pt) or face["polygon"].touches(pt):
                key = (pi, fi)
                if key in self.selected:
                    self.selected.remove(key)
                else:
                    self.selected.add(key)

                # update only the face that changed + its piece outline
                self._update_face_style(pi, fi)
                self._update_combined_outline(pi)

                self.status.set_text(self._status_text())
                self.fig.canvas.draw_idle()
                return

    def _on_key(self, event):
        if event.key in ("enter", "d"):
            self.done = True
            plt.close(self.fig)
        elif event.key == "escape":
            self.cancelled = True
            self.selected.clear()
            plt.close(self.fig)
        elif event.key == "a":
            self.selected = {(pi, fi) for pi, fi, _ in self.flat_faces}
            for pi, fi, _ in self.flat_faces:
                self._update_face_style(pi, fi)
            self._update_all_combined_outlines()
            self.status.set_text(self._status_text())
            self.fig.canvas.draw_idle()
        elif event.key == "c":
            self.selected.clear()
            for pi, fi, _ in self.flat_faces:
                self._update_face_style(pi, fi)
            self._update_all_combined_outlines()
            self.status.set_text(self._status_text())
            self.fig.canvas.draw_idle()

    def run(self):
        plt.show(block=True)

        if self.cancelled:
            return []

        # ---- build the final combined outlines (what you actually want) ----
        from collections import defaultdict
        from shapely.ops import unary_union

        by_piece = defaultdict(list)
        for pi, fi, face in self.flat_faces:
            if (pi, fi) in self.selected:
                by_piece[pi].append(face["polygon"])

        result = []
        for pi, polys in sorted(by_piece.items()):
            try:
                u = unary_union(polys)
                if u.is_empty:
                    continue
                if u.geom_type == "MultiPolygon":
                    u = max(u.geoms, key=lambda g: g.area)
                if u.geom_type != "Polygon" or u.exterior is None:
                    continue

                coords = list(u.exterior.coords)
                segs = [(coords[i], coords[i+1]) for i in range(len(coords)-1)]
                result.append({
                    "segments": segs,
                    "points": coords[:-1],
                    "area": float(u.area),
                    "bbox": u.bounds,
                    "source_piece": pi,
                    "closed": True,
                    # keep empty for compatibility with write_patterns_txt / render
                    "size_variants": [],
                    "path_ids": [],          # no longer meaningful
                    "perimeter": float(u.length),
                })
            except Exception:
                continue

        return result


def select_faces_pyside6(faces_per_piece, lines=None, assembled=None,
                         text_spans=None, name_hints=None):
    """
    Desktop picker. Hover highlights a whole piece. First click selects it.
    Later clicks toggle inner faces. Alt-click drops the piece.
    Returns combined outlines, same shape as FaceSelector.run().
    """
    import sys
    from PySide6.QtCore import Qt, QPointF, QTimer
    from PySide6.QtGui import (
        QBrush, QColor, QPainter, QPainterPath, QPen, QPolygonF,
    )
    from PySide6.QtWidgets import (
        QApplication, QCheckBox, QDialog, QDoubleSpinBox, QFrame,
        QGraphicsPolygonItem, QGraphicsPathItem, QGraphicsLineItem,
        QGraphicsScene, QGraphicsView, QGridLayout, QGroupBox, QHBoxLayout,
        QLabel, QLineEdit, QMessageBox, QPushButton, QScrollArea, QSpinBox,
        QVBoxLayout, QWidget,
    )
    from shapely.ops import unary_union
    from shapely.geometry import Polygon

    lines = lines or []
    text_spans = text_spans or []
    name_hints = name_hints or []    
    pieces = {pi: fl for pi, fl in faces_per_piece}

    # One polygon per source piece (union of faces) for text assignment
    _assign_pieces = []
    _assign_pis = []
    for pi, fl in faces_per_piece:
        try:
            polys = []
            for face in fl:
                pts = face.get("points") or []
                if len(pts) < 3:
                    continue
                poly = Polygon([(float(x), float(y)) for x, y in pts])
                if not poly.is_valid:
                    poly = poly.buffer(0)
                if not poly.is_empty:
                    polys.append(poly)
            if not polys:
                continue
            u = unary_union(polys)
            if u.geom_type == "MultiPolygon":
                u = max(u.geoms, key=lambda g: g.area)
            if u.geom_type != "Polygon":
                continue
            coords = list(u.exterior.coords)
            _assign_pieces.append({"points": coords[:-1], "source_piece": pi})
            _assign_pis.append(pi)
        except Exception:
            continue
    _span_pools = assign_spans_to_pieces(_assign_pieces, text_spans)
    _pool_by_pi = {pi: pool for pi, pool in zip(_assign_pis, _span_pools)}

    if assembled is not None:
        r = assembled["global_rect"]
        x0, y0, x1, y1 = r.x0 - 20, r.y0 - 20, r.x1 + 20, r.y1 + 20
    else:
        boxes = [f["bbox"] for fl in pieces.values() for f in fl]
        if boxes:
            x0 = min(b[0] for b in boxes) - 20
            y0 = min(b[1] for b in boxes) - 20
            x1 = max(b[2] for b in boxes) + 20
            y1 = max(b[3] for b in boxes) + 20
        else:
            x0 = y0 = 0.0
            x1 = y1 = 1.0

    class FaceItem(QGraphicsPolygonItem):
        def __init__(self, pi, fi, pts):
            super().__init__(QPolygonF([QPointF(p[0], p[1]) for p in pts]))
            self.pi = pi
            self.fi = fi
            self.setAcceptHoverEvents(True)
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            self.setZValue(1)

        def hoverEnterEvent(self, event):
            self.scene().picker.hover_piece(self.pi)
            super().hoverEnterEvent(event)

        def hoverLeaveEvent(self, event):
            self.scene().picker.schedule_unhover(self.pi)
            super().hoverLeaveEvent(event)

        def mousePressEvent(self, event):
            if event.button() == Qt.MouseButton.LeftButton:
                alt = bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
                self.scene().picker.click_face(self.pi, self.fi, alt)
                event.accept()
                return
            super().mousePressEvent(event)

    class PatternView(QGraphicsView):
        def __init__(self, scene):
            super().__init__(scene)
            self.setRenderHint(QPainter.RenderHint.Antialiasing)
            self.setFrameShape(QFrame.Shape.NoFrame)
            self.setBackgroundBrush(QColor("#f3f3f3"))
            self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
            self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
            self.setMouseTracking(True)
            self._panning = False
            self._pan_pos = None

        def wheelEvent(self, event):
            factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
            self.scale(factor, factor)

        def mousePressEvent(self, event):
            hit = None
            for it in self.items(event.pos()):
                if isinstance(it, FaceItem):
                    hit = it
                    break
            if event.button() == Qt.MouseButton.LeftButton and hit is None:
                self._panning = True
                self._pan_pos = event.pos()
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                event.accept()
                return
            super().mousePressEvent(event)

        def mouseMoveEvent(self, event):
            if self._panning and self._pan_pos is not None:
                d = event.pos() - self._pan_pos
                self._pan_pos = event.pos()
                self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - d.x())
                self.verticalScrollBar().setValue(self.verticalScrollBar().value() - d.y())
                return
            super().mouseMoveEvent(event)

        def mouseReleaseEvent(self, event):
            if self._panning:
                self._panning = False
                self._pan_pos = None
                self.setCursor(Qt.CursorShape.ArrowCursor)
                event.accept()
                return
            super().mouseReleaseEvent(event)

    class Picker(QDialog):
        def __init__(self, subtitle="", initial_active=None, initial_off=None):
            super().__init__()
            self.setWindowTitle(
                "Select pattern outlines" + (f" — {subtitle}" if subtitle else "")
            )
            self.resize(1400, 900)
            self.active = set(initial_active or [])
            self.off = set(initial_off or [])
            self.hover_pi = None
            self.output = []
            self.face_items = []
            self.outline_items = []

            self.scene = QGraphicsScene(self)
            self.scene.picker = self
            self.scene.setSceneRect(x0, y0, x1 - x0, y1 - y0)
            self.view = PatternView(self.scene)

            for pi, fl in faces_per_piece:
                for fi, face in enumerate(fl):
                    item = FaceItem(pi, fi, face["points"])
                    self.scene.addItem(item)
                    self.face_items.append(item)

            for obj in lines:
                color = QColor("#e31a1c" if obj["type"] == "grain" else "#6a3d9a")
                pen = QPen(color)
                pen.setCosmetic(True)
                pen.setWidthF(2.0)
                for a, b in obj.get("all_segments") or []:
                    ln = QGraphicsLineItem(a[0], a[1], b[0], b[1])
                    ln.setPen(pen)
                    ln.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
                    ln.setZValue(8)
                    self.scene.addItem(ln)

            self._pool_by_pi = _pool_by_pi
            self._name_hints = name_hints
            # Identity labels on every piece (help choose what to select)
            self._label_items = []
            for pi, pool in _pool_by_pi.items():
                id_spans = identity_spans_for_overlay(
                    pool, name_hints=name_hints
                )
                add_span_text_items(
                    self.scene,
                    id_spans,
                    lambda x, y: (float(x), float(y)),
                    z=9,
                )            

            hint = QLabel(
                (subtitle + "\n\n" if subtitle else "")
                + "Red = grain, purple = fold. Hover highlights a piece. "
                "Click selects it. Click an inner face to toggle it. "
                "Alt-click drops the piece. Drag the background to pan, wheel to zoom."
            )
            hint.setWordWrap(True)
            self.status = QLabel()

            all_btn = QPushButton("All")
            clear_btn = QPushButton("Clear")
            approve = QPushButton("Approve")
            cancel = QPushButton("Cancel")
            approve.setObjectName("approve")
            all_btn.clicked.connect(self.select_all)
            clear_btn.clicked.connect(self.clear)
            approve.clicked.connect(self.approve)
            cancel.clicked.connect(self.reject)

            row = QHBoxLayout()
            row.addWidget(all_btn)
            row.addWidget(clear_btn)
            row.addStretch(1)
            row.addWidget(cancel)
            row.addWidget(approve)

            lay = QVBoxLayout(self)
            lay.setContentsMargins(10, 10, 10, 10)
            lay.addWidget(hint)
            lay.addWidget(self.view, 1)
            lay.addLayout(row)
            lay.addWidget(self.status)
            self.restyle_all()
            self.update_status()

        def showEvent(self, event):
            super().showEvent(event)
            self.view.fitInView(self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

        def color_for(self, pi, alpha):
            c = QColor("#475461")
            c.setAlpha(alpha)
            return c

        def restyle_all(self):
            for it in self.face_items:
                self.apply_style(it)
            self.refresh_outlines()
            self.update_status()

        def restyle_piece(self, pi):
            for it in self.face_items:
                if it.pi == pi:
                    self.apply_style(it)

        def apply_style(self, it):
            on_piece = it.pi in self.active
            face_on = on_piece and (it.pi, it.fi) not in self.off
            hovered = it.pi == self.hover_pi
            if on_piece and face_on:
                alpha = 210 if hovered else 175
            elif hovered:
                alpha = 120
            else:
                alpha = 40
            it.setBrush(QBrush(self.color_for(it.pi, alpha)))
            pen = QPen(QColor(40, 40, 40, 200 if face_on else 90))
            pen.setCosmetic(True)
            pen.setWidthF(1.6 if face_on else 0.9)
            it.setPen(pen)

        def hover_piece(self, pi):
            if self.hover_pi == pi:
                return
            old = self.hover_pi
            self.hover_pi = pi
            if old is not None:
                self.restyle_piece(old)
            self.restyle_piece(pi)

        def schedule_unhover(self, pi):
            def check():
                if self.hover_pi != pi:
                    return
                pos = self.view.mapFromGlobal(self.cursor().pos())
                still = any(
                    isinstance(it, FaceItem) and it.pi == pi
                    for it in self.view.items(pos)
                )
                if still:
                    return
                self.hover_pi = None
                self.restyle_piece(pi)
            QTimer.singleShot(0, check)

        def click_face(self, pi, fi, alt):
            if alt:
                self.active.discard(pi)
                self.off = {k for k in self.off if k[0] != pi}
            elif pi not in self.active:
                self.active.add(pi)
            else:
                key = (pi, fi)
                if key in self.off:
                    self.off.remove(key)
                else:
                    self.off.add(key)
                fl = pieces[pi]
                if all((pi, i) in self.off for i in range(len(fl))):
                    self.active.discard(pi)
                    self.off = {k for k in self.off if k[0] != pi}
            self.restyle_all()

        def select_all(self):
            self.off.clear()
            self.active = {pi for pi, _fl in faces_per_piece}
            self.restyle_all()

        def clear(self):
            self.active.clear()
            self.off.clear()
            self.restyle_all()

        def refresh_outlines(self):
            for it in self.outline_items:
                self.scene.removeItem(it)
            self.outline_items.clear()
            for pi in self.active:
                fl = pieces[pi]
                polys = [fl[fi]["polygon"] for fi in range(len(fl)) if (pi, fi) not in self.off]
                if not polys:
                    continue
                try:
                    u = unary_union(polys)
                    # Close micro-gaps so strip + body become one polygon
                    u = u.buffer(0.5, join_style=2).buffer(-0.5, join_style=2)
                except Exception:
                    continue
                if u.is_empty:
                    continue
                geoms = list(u.geoms) if u.geom_type == "MultiPolygon" else [u]
                for g in geoms:
                    if g.geom_type != "Polygon" or g.is_empty:
                        continue
                    path = QPainterPath()
                    coords = list(g.exterior.coords)
                    path.moveTo(coords[0][0], coords[0][1])
                    for x, y in coords[1:]:
                        path.lineTo(x, y)
                    path.closeSubpath()
                    glow = QGraphicsPathItem(path)
                    gpen = QPen(QColor(255, 255, 255, 180))
                    gpen.setCosmetic(True)
                    gpen.setWidthF(6)
                    glow.setPen(gpen)
                    glow.setBrush(QBrush(Qt.BrushStyle.NoBrush))
                    glow.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
                    glow.setZValue(5)
                    core = QGraphicsPathItem(path)
                    cpen = QPen(QColor(0, 0, 0))
                    cpen.setCosmetic(True)
                    cpen.setWidthF(2.4)
                    core.setPen(cpen)
                    core.setBrush(QBrush(Qt.BrushStyle.NoBrush))
                    core.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
                    core.setZValue(6)
                    self.scene.addItem(glow)
                    self.scene.addItem(core)
                    self.outline_items.extend((glow, core))

        def update_status(self):
            total = sum(len(fl) for fl in pieces.values())
            n = 0
            for pi, fl in pieces.items():
                if pi in self.active:
                    n += sum(1 for fi in range(len(fl)) if (pi, fi) not in self.off)
            self.status.setText(
                f"Pieces {len(self.active)}/{len(pieces)}    faces {n}/{total}"
            )

        def build_result(self):
            result = []
            for pi, fl in faces_per_piece:
                if pi not in self.active:
                    continue
                chosen = [fi for fi in range(len(fl)) if (pi, fi) not in self.off]
                polys = [fl[fi]["polygon"] for fi in chosen]
                if not polys:
                    continue
                try:
                    u = unary_union(polys)
                    u = u.buffer(0.5, join_style=2).buffer(-0.5, join_style=2)
                    if u.is_empty:
                        continue
                    if u.geom_type == "MultiPolygon":
                        u = max(u.geoms, key=lambda g: g.area)
                    if u.geom_type != "Polygon":
                        continue
                    coords = list(u.exterior.coords)
                    result.append({
                        "segments": [(coords[i], coords[i + 1]) for i in range(len(coords) - 1)],
                        "points": coords[:-1],
                        "area": float(u.area),
                        "bbox": u.bounds,
                        "source_piece": pi,
                        "selected_faces": chosen,
                        "closed": True,
                        "size_variants": [],
                        "path_ids": [],
                        "perimeter": float(u.length),
                    })
                except Exception:
                    continue
            return result

        def approve(self):
            self.output = self.build_result()
            self.accept()

    def ask_fabrics():
        class FabricDialog(QDialog):
            def __init__(self):
                super().__init__()
                self.setWindowTitle("Fabrics")
                self.resize(520, 460)
                self.specs = []
                self.rows = []

                self.count = QSpinBox()
                self.count.setRange(1, 12)
                self.count.setValue(1)

                self.form = QVBoxLayout()
                inner = QWidget()
                inner.setLayout(self.form)
                scroll = QScrollArea()
                scroll.setWidgetResizable(True)
                scroll.setWidget(inner)

                cont = QPushButton("Continue")
                cont.setObjectName("approve")
                cancel = QPushButton("Cancel")
                cont.clicked.connect(self.finish)
                cancel.clicked.connect(self.reject)
                row = QHBoxLayout()
                row.addStretch(1)
                row.addWidget(cancel)
                row.addWidget(cont)

                lay = QVBoxLayout(self)
                lay.addWidget(QLabel("How many types of fabric do you want to use? [main, lining, etc.]"))
                lay.addWidget(self.count)
                lay.addWidget(scroll, 1)
                lay.addLayout(row)
                self.rebuild()
                self.count.valueChanged.connect(self.rebuild)

            def rebuild(self):
                old = [
                    (name.text(), width.value(), direc.isChecked())
                    for name, width, direc in self.rows
                ]
                while self.form.count():
                    item = self.form.takeAt(0)
                    if item.widget():
                        item.widget().deleteLater()
                self.rows = []
                for i in range(self.count.value()):
                    box = QGroupBox(f"Fabric {i + 1}")
                    grid = QGridLayout(box)
                    name = QLineEdit(old[i][0] if i < len(old) else f"Fabric {i + 1}")
                    width = QDoubleSpinBox()
                    width.setRange(10, 500)
                    width.setDecimals(1)
                    width.setSuffix(" cm")
                    width.setValue(old[i][1] if i < len(old) else 140.0)
                    direc = QCheckBox("Directional print")
                    if i < len(old):
                        direc.setChecked(old[i][2])
                    grid.addWidget(QLabel("Name"), 0, 0)
                    grid.addWidget(name, 0, 1)
                    grid.addWidget(QLabel("Width"), 1, 0)
                    grid.addWidget(width, 1, 1)
                    grid.addWidget(direc, 2, 0, 1, 2)
                    self.form.addWidget(box)
                    self.rows.append((name, width, direc))
                self.form.addStretch(1)

            def finish(self):
                specs, names = [], []
                for name, width, direc in self.rows:
                    n = name.text().strip()
                    if not n:
                        QMessageBox.warning(self, "Fabrics", "Every fabric needs a name.")
                        return
                    if n in names:
                        QMessageBox.warning(self, "Fabrics", f"Duplicate name: {n}")
                        return
                    names.append(n)
                    specs.append({
                        "name": n,
                        "width": float(width.value()),
                        "directional": bool(direc.isChecked()),
                    })
                self.specs = specs
                self.accept()

        dlg = FabricDialog()
        fit_dialog_on_screen(dlg)
        if dlg.exec() != QDialog.Accepted:
            return None
        return {
            "fabric_specs": dlg.specs,
        }

    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setQuitOnLastWindowClosed(False)    
    app.setStyleSheet("""
        QDialog { background: #fafafa; }
        QLabel { color: #222; font-size: 13px; }
        QPushButton {
            background: white; border: 1px solid #ccc; border-radius: 6px;
            padding: 6px 14px; font-size: 13px;
        }
        QPushButton:hover { background: #f0f0f0; }
        QPushButton#approve { background: #1f6feb; color: white; border: none; }
        QPushButton#approve:hover { background: #1858c4; }
    """)

    def ask_copies(spec, pieces, previous):
        class CopyView(QGraphicsView):
            def __init__(self, scene, on_move):
                super().__init__(scene)
                self.on_move = on_move
                self.setRenderHint(QPainter.RenderHint.Antialiasing)
                self.setFrameShape(QFrame.Shape.NoFrame)
                self.setBackgroundBrush(QColor("#f3f3f3"))
                self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
                self._panning = False
                self._pan_pos = None

            def wheelEvent(self, event):
                factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
                self.scale(factor, factor)
                self.on_move()

            def mousePressEvent(self, event):
                if event.button() == Qt.MouseButton.LeftButton:
                    self._panning = True
                    self._pan_pos = event.pos()
                    self.setCursor(Qt.CursorShape.ClosedHandCursor)
                    event.accept()
                    return
                super().mousePressEvent(event)

            def mouseMoveEvent(self, event):
                if self._panning and self._pan_pos is not None:
                    d = event.pos() - self._pan_pos
                    self._pan_pos = event.pos()
                    self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - d.x())
                    self.verticalScrollBar().setValue(self.verticalScrollBar().value() - d.y())
                    self.on_move()
                    return
                super().mouseMoveEvent(event)

            def mouseReleaseEvent(self, event):
                if self._panning:
                    self._panning = False
                    self._pan_pos = None
                    self.setCursor(Qt.CursorShape.ArrowCursor)
                    self.on_move()
                    event.accept()
                    return
                super().mouseReleaseEvent(event)

            def resizeEvent(self, event):
                super().resizeEvent(event)
                self.on_move()

            def scrollContentsBy(self, dx, dy):
                super().scrollContentsBy(dx, dy)
                self.on_move()

        class CopiesDialog(QDialog):
            def __init__(self):
                super().__init__()
                self.setWindowTitle(f"Copies — {spec['name']}")
                self.resize(1100, 800)
                self.went_back = False
                self.spins = []
                self.anchors = []
                self.polys = []

                self.scene = QGraphicsScene(self)
                self.view = CopyView(self.scene, self.place_editors)
                boxes = [p["bbox"] for p in pieces if p.get("bbox")]
                if boxes:
                    x0 = min(b[0] for b in boxes) - 40
                    y0 = min(b[1] for b in boxes) - 40
                    x1 = max(b[2] for b in boxes) + 40
                    y1 = max(b[3] for b in boxes) + 40
                    self.scene.setSceneRect(x0, y0, x1 - x0, y1 - y0)

                for i, p in enumerate(pieces):
                    pts = p.get("points") or []
                    if len(pts) < 3:
                        self.polys.append(None)
                        continue
                    item = QGraphicsPolygonItem(QPolygonF([QPointF(x, y) for x, y in pts]))
                    colour = QColor("#4c78a8")
                    colour.setAlpha(160)
                    item.setBrush(QBrush(colour))
                    pen = QPen(QColor(0, 0, 0))
                    pen.setCosmetic(True)
                    pen.setWidthF(2.2)
                    item.setPen(pen)
                    item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
                    self.scene.addItem(item)
                    self.polys.append(item)

                    poly = Polygon([(float(x), float(y)) for x, y in pts])
                    cx, cy = label_point_inside(poly, tolerance=5.0)  # PDF units
                    spin = QSpinBox(self.view.viewport())
                    spin.setRange(1, 99)
                    spin.setFixedWidth(72)
                    spin.setValue(int(previous.get(p.get("source_piece"), 1)))
                    self.spins.append(spin)
                    self.anchors.append((cx, cy, spin))

                # Identity labels (name + number) on each outline
                try:
                    pools = assign_spans_to_pieces(pieces, text_spans)
                    for p, pool in zip(pieces, pools):
                        id_spans = identity_spans_for_overlay(
                            pool, name_hints=name_hints
                        )
                        add_span_text_items(
                            self.scene,
                            id_spans,
                            lambda x, y: (float(x), float(y)),
                            z=9,
                        )
                except Exception as e:
                    print(f"  copies UI text overlay: {e}", flush=True)
                    
                back = QPushButton("Back")
                cont = QPushButton("Continue")
                cont.setObjectName("approve")
                back.clicked.connect(self.go_back)
                cont.clicked.connect(self.accept)
                buttons = QHBoxLayout()
                buttons.addWidget(back)
                buttons.addStretch(1)
                buttons.addWidget(cont)

                lay = QVBoxLayout(self)
                lay.addWidget(QLabel(
                    f"{spec['name']}: set how many copies to cut for each piece. "
                    "Drag to pan, wheel to zoom."
                ))
                if not pieces:
                    lay.addWidget(QLabel("Nothing selected. Go back, or continue to skip this fabric."))
                lay.addWidget(self.view, 1)
                lay.addLayout(buttons)

            def showEvent(self, event):
                super().showEvent(event)
                self.view.fitInView(self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
                self.place_editors()

            def place_editors(self):
                vp = self.view.viewport().rect()
                for cx, cy, spin in self.anchors:
                    pt = self.view.mapFromScene(QPointF(cx, cy))
                    x, y = int(pt.x()), int(pt.y())
                    visible = vp.contains(x, y)
                    spin.setVisible(visible)
                    if not visible:
                        continue
                    spin.move(x - spin.width() // 2, y - spin.height() // 2)
                    spin.raise_()

            def go_back(self):
                self.went_back = True
                self.reject()

            def values(self):
                return [int(s.value()) for s in self.spins]

        dlg = CopiesDialog()
        fit_dialog_on_screen(dlg)
        if dlg.exec() == QDialog.Accepted:
            return dlg.values()
        if dlg.went_back:
            return None
        return "cancel"

    setup = ask_fabrics()
    if not setup:
        return {"fabrics": []}

    specs = setup["fabric_specs"]

    fabrics_out = []
    for i, spec in enumerate(specs):
        kind = "directional" if spec["directional"] else "non-directional"
        subtitle = (
            f"Fabric {i + 1}/{len(specs)}: {spec['name']} "
            f"({spec['width']:.0f} cm, {kind})"
        )
        remembered_active = set()
        remembered_off = set()
        remembered_copies = {}
        while True:
            dlg = Picker(subtitle, remembered_active, remembered_off)
            fit_dialog_on_screen(dlg)
            if dlg.exec() != QDialog.Accepted:
                return {"fabrics": []}
            remembered_active = set(dlg.active)
            remembered_off = set(dlg.off)
            choice = ask_copies(spec, dlg.output, remembered_copies)
            if choice is None:
                continue
            if choice == "cancel":
                return {"fabrics": []}
            for p, n in zip(dlg.output, choice):
                p["copies"] = n
                remembered_copies[p.get("source_piece")] = n
            fabrics_out.append({
                "name": spec["name"],
                "width": spec["width"],
                "width_unit": "cm",
                "directional": spec["directional"],
                "pieces": dlg.output,
            })
            break

    return {
        "fabrics": fabrics_out,
    }


def select_faces_interactive(page, faces_per_piece, assembled=None):
    selector = FaceSelector(page, faces_per_piece, assembled=assembled)
    return selector.run()
    

def detect_special_lines(page,
                         min_shaft_length=20.0,
                         arrow_search_radius=12.0,
                         max_arrow_size=35.0,
                         max_arrow_segments=30,
                         min_arrow_width=0.7,
                         point_tol=1.0,
                         min_crossbar_length=4.0,
                         max_crossbar_length=90.0,
                         min_shaft_to_crossbar_ratio=1.5,
                         join_gap=8.0,
                         collinear_dot_min=0.98,
                         perp_dot_max=0.35,
                         min_fold_ends=1):
    """
    Unified grain/fold detection from straight runs + arrow sites.

    Grain: long run with arrow(s) near its own endpoints.
    Fold:  long run with short perpendicular run(s) at end(s)
           and arrow(s) near the outer end of those short runs.

    Shaft-first: all straight geometry is collected first; arrows are
    resolved only relative to concrete shafts. Short fold brackets are
    never excluded early.
    
    Fold crossbars must satisfy:
        min_crossbar_length ≤ bar ≤ min(max_crossbar_length, shaft / min_shaft_to_crossbar_ratio)
        so the shaft is at least min_shaft_to_crossbar_ratio times longer than each bar.
    """
    from collections import defaultdict
    import math

    drawings = page.get_drawings()

    def quant(p):
        return (round(p[0] / point_tol), round(p[1] / point_tol))

    def dist(a, b):
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def sub(a, b):
        return (a[0] - b[0], a[1] - b[1])

    def nrm(v):
        l = math.hypot(v[0], v[1])
        if l < 1e-12:
            return (0.0, 0.0)
        return (v[0] / l, v[1] / l)

    def dot(u, v):
        return u[0] * v[0] + u[1] * v[1]

    def seg_dir_from_item(item):
        """Approximate unit direction from a path item ('l' or 'c')."""
        op = item[0]
        try:
            if op == "l":
                p1, p2 = item[1], item[2]
                return nrm(sub((p2.x, p2.y), (p1.x, p1.y)))
            if op == "c":
                p0, p3 = item[1], item[4]
                return nrm(sub((p3.x, p3.y), (p0.x, p0.y)))
        except Exception:
            return (0.0, 0.0)
        return (0.0, 0.0)

    def angle_deg_undirected(u, v):
        """Angle between directions in [0, 90]."""
        a = abs(dot(u, v))
        a = 0.0 if a < 0.0 else (1.0 if a > 1.0 else a)
        return math.degrees(math.acos(a))

    def arrow_has_angled_segment(segments, shaft_dir, min_deg=10.0, max_deg=80.0):
        """True if at least one segment is angled relative to shaft_dir."""
        if shaft_dir == (0.0, 0.0):
            return True
        for a, b in segments:
            d = nrm(sub(b, a))
            if d == (0.0, 0.0):
                continue
            ang = angle_deg_undirected(shaft_dir, d)
            if min_deg <= ang <= max_deg:
                return True
        return False

    # ------------------------------------------------------------------
    # 1) Collect ALL straight "l" segments + arrow candidates
    #    (no path is excluded from geometry)
    # ------------------------------------------------------------------
    segments = []
    arrow_paths = []

    for path_idx, path in enumerate(drawings):
        width = float(path.get("width") or 0.0)
        color = path.get("color")
        items = path.get("items", [])

        r = path.get("rect")
        segs_all = path_to_segments(path)

        # Record arrow candidates (geometry is still extracted below)
        if r is not None and segs_all:
            size = max(r.width, r.height)
            nseg = len(segs_all)
            thin = 0 < width < min_arrow_width
            if size <= max_arrow_size and nseg <= max_arrow_segments and not thin:
                arrow_paths.append({
                    "path": path,
                    "segments": segs_all,
                    "center": ((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2),
                    "path_id": path_idx,
                })

        # Always collect straight segments
        for item in items:
            if item[0] != "l":
                continue
            p1, p2 = item[1], item[2]
            a = (p1.x, p1.y)
            b = (p2.x, p2.y)
            length = dist(a, b)
            if length < 1.0:
                continue
            d = nrm(sub(b, a))
            segments.append({
                "a": a,
                "b": b,
                "length": length,
                "dir": d,
                "width": round(width, 2),
                "color": tuple(round(float(c), 3) for c in color[:3]) if color else None,
                "path": path,
                "path_id": path_idx,
            })

    if not segments:
        return []

    # ------------------------------------------------------------------
    # 2) Merge collinear endpoint-linked segments into runs
    # ------------------------------------------------------------------
    parent = list(range(len(segments)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    cell = max(join_gap * 1.5, 4.0)
    grid = defaultdict(list)

    def cell_of(p):
        return (int(p[0] // cell), int(p[1] // cell))

    for i, s in enumerate(segments):
        grid[cell_of(s["a"])].append((i, "a"))
        grid[cell_of(s["b"])].append((i, "b"))

    neigh = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]

    for i, s in enumerate(segments):
        for ep_name, ep in (("a", s["a"]), ("b", s["b"])):
            cx, cy = cell_of(ep)
            for dx, dy in neigh:
                for j, other_ep_name in grid.get((cx + dx, cy + dy), []):
                    if j <= i:
                        continue
                    t = segments[j]
                    if s["width"] != t["width"] or s["color"] != t["color"]:
                        continue
                    q = t[other_ep_name]
                    if dist(ep, q) > join_gap:
                        continue
                    if abs(dot(s["dir"], t["dir"])) < collinear_dot_min:
                        continue
                    union(i, j)

    groups = defaultdict(list)
    for i in range(len(segments)):
        groups[find(i)].append(i)

    runs = []
    for idxs in groups.values():
        segs = [segments[i] for i in idxs]
        length = sum(s["length"] for s in segs)
        longest = max(segs, key=lambda s: s["length"])
        direction = longest["dir"]

        counts = defaultdict(int)
        sample = {}
        for s in segs:
            for p in (s["a"], s["b"]):
                qp = quant(p)
                counts[qp] += 1
                sample[qp] = p
        terminals = [sample[q] for q, c in counts.items() if c == 1]

        if len(terminals) < 2:
            pts = [p for s in segs for p in (s["a"], s["b"])]
            best_d = -1.0
            t0 = t1 = pts[0]
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    d = dist(pts[i], pts[j])
                    if d > best_d:
                        best_d = d
                        t0, t1 = pts[i], pts[j]
            terminals = [t0, t1]
        elif len(terminals) > 2:
            best_d = -1.0
            t0, t1 = terminals[0], terminals[1]
            for i in range(len(terminals)):
                for j in range(i + 1, len(terminals)):
                    d = dist(terminals[i], terminals[j])
                    if d > best_d:
                        best_d = d
                        t0, t1 = terminals[i], terminals[j]
            terminals = [t0, t1]

        draw_segs = [(s["a"], s["b"]) for s in segs]
        path_ids = sorted({s["path_id"] for s in segs})

        runs.append({
            "seg_idxs": list(idxs),
            "segments": draw_segs,
            "max_l": max(s["length"] for s in segs),
            "length": length,
            "direction": direction,
            "terminals": (terminals[0], terminals[1]),
            "width": longest["width"],
            "color": longest["color"],
            "path_ids": path_ids,
        })

    long_runs = [r for r in runs if r["max_l"] >= min_shaft_length]
    long_runs.sort(key=lambda r: r["max_l"], reverse=True)

    short_runs = [
        r for r in runs
        if min_crossbar_length <= r["length"] <= max_crossbar_length
    ]

    def max_crossbar_for_shaft(shaft_len):
        """Upper length for a fold bracket on this shaft."""
        return min(
            max_crossbar_length,
            shaft_len / min_shaft_to_crossbar_ratio,
        )

    def arrow_hits_point(ap, point, radius):
        if dist(ap["center"], point) <= radius:
            return True
        for a, b in ap["segments"]:
            if dist(a, point) <= radius or dist(b, point) <= radius:
                return True
        return False

    def arrow_near(point, radius, shaft_dir=None):
        for ap in arrow_paths:
            if not arrow_hits_point(ap, point, radius):
                continue
            if shaft_dir is not None and not arrow_has_angled_segment(ap["segments"], shaft_dir):
                continue
            return True
        return False

    def arrows_for_render(point, radius, shaft_dir=None):
        out = []
        for ap in arrow_paths:
            if not arrow_hits_point(ap, point, radius):
                continue
            if shaft_dir is not None and not arrow_has_angled_segment(ap["segments"], shaft_dir):
                continue
            out.append(ap)
        return out

    # ------------------------------------------------------------------
    # 3) Classify each long run (longest first; consume fold crossbars)
    # ------------------------------------------------------------------
    results = []
    used_seg_idxs = set()

    for L in long_runs:
        if set(L["seg_idxs"]) & used_seg_idxs:
            continue

        ep1, ep2 = L["terminals"]
        ldir = L["direction"]

        bar_max = max_crossbar_for_shaft(L["length"])

        # Grain ends: arrow near the shaft terminal itself
        grain_ends = []
        grain_arrows = []
        for ep in (ep1, ep2):
            if arrow_near(ep, arrow_search_radius, shaft_dir=ldir):
                grain_ends.append(ep)
                grain_arrows.extend(arrows_for_render(ep, arrow_search_radius, shaft_dir=ldir))

        # Fold ends: external short perpendicular runs
        fold_ends = 0
        fold_bars = []
        fold_arrows = []

        for ep in (ep1, ep2):
            best = None  # (inner_dist, short_run, outer, arrows)
            for S in short_runs:
                if set(S["seg_idxs"]) & set(L["seg_idxs"]):
                    continue
                if set(S["seg_idxs"]) & used_seg_idxs:
                    continue
                if S["length"] > bar_max:
                    continue
                # real fold brackets match shaft stroke; arrow edges do not
                if S["width"] != L["width"]:
                    continue
                if abs(dot(ldir, S["direction"])) > perp_dot_max:
                    continue

                s0, s1 = S["terminals"]
                d0 = dist(s0, ep)
                d1 = dist(s1, ep)
                if min(d0, d1) > join_gap:
                    continue

                if d0 <= d1:
                    inner, outer, inner_d = s0, s1, d0
                else:
                    inner, outer, inner_d = s1, s0, d1

                if not arrow_near(outer, arrow_search_radius, shaft_dir=ldir):
                    continue

                arr = arrows_for_render(outer, arrow_search_radius, shaft_dir=ldir)
                if best is None or inner_d < best[0]:
                    best = (inner_d, S, outer, arr)

            if best is not None:
                fold_ends += 1
                fold_bars.append(best[1])
                fold_arrows.extend(best[3])

        is_fold = fold_ends >= min_fold_ends
        is_grain = len(grain_ends) >= 1

        # Single-path U: short perp arms live inside the same long run
        if not is_fold and is_grain:
            own_short_perp = 0
            own_arrows = []
            for ep in (ep1, ep2):
                for si in L["seg_idxs"]:
                    s = segments[si]
                    if s["length"] < min_crossbar_length or s["length"] > bar_max:
                        continue
                    if s["width"] != L["width"]:
                        continue
                    if abs(dot(ldir, s["dir"])) > perp_dot_max:
                        continue
                    d0 = dist(s["a"], ep)
                    d1 = dist(s["b"], ep)
                    if min(d0, d1) > join_gap:
                        continue
                    outer = s["b"] if d0 <= d1 else s["a"]
                    if dist(outer, ep) < min_crossbar_length * 0.5:
                        continue
                    if arrow_near(outer, arrow_search_radius, shaft_dir=ldir):
                        own_short_perp += 1
                        own_arrows.extend(
                            arrows_for_render(outer, arrow_search_radius, shaft_dir=ldir)
                        )
            if own_short_perp >= min_fold_ends:
                is_fold = True
                fold_arrows = own_arrows

        if not is_fold and not is_grain:
            continue

        # Prefer fold when both could match (brackets + arrows near shaft ends)
        if is_fold:
            line_type = "fold"
            arrows = fold_arrows
            score = 100 + fold_ends * 10 + len(arrows)
            used_seg_idxs.update(L["seg_idxs"])
            for b in fold_bars:
                used_seg_idxs.update(b["seg_idxs"])
        else:
            line_type = "grain"
            arrows = grain_arrows
            score = len(grain_ends) * 10 + len(arrows)
            used_seg_idxs.update(L["seg_idxs"])

        # Consume only the geometry that belongs to the arrows we just used.
        # This prevents arrow edges from becoming false short shafts later,
        # while leaving nearby fold brackets / other shafts completely free.
        used_arrow_path_ids = {ap["path_id"] for ap in arrows}
        for i, s in enumerate(segments):
            if i in used_seg_idxs:
                continue
            if s["path_id"] in used_arrow_path_ids:
                used_seg_idxs.add(i)

        # de-dup arrows
        uniq = {}
        for a in arrows:
            uniq[id(a["path"])] = a
        arrows = list(uniq.values())

        extra = []
        if is_fold:
            for b in fold_bars:
                extra.extend(b["segments"])
        for a in arrows:
            extra.extend(a["segments"])

        results.append({
            "type": line_type,
            "shaft": {
                "path": None,
                "segments": L["segments"],
                "length": L["length"],
                "endpoints": L["terminals"],
                "rect": None,
                "num_segments": len(L["segments"]),
                "path_ids": L["path_ids"],
            },
            "arrows": arrows,
            "crossbars": fold_bars if is_fold else [],
            "score": score,
            "segments": L["segments"],
            "all_segments": L["segments"] + extra,
        })

    results.sort(key=lambda x: x["score"], reverse=True)
    return results


def parse_page_spec(spec, doc):
    """None → all pages. '0-2,5' → those indices."""
    if spec is None:
        return list(range(len(doc)))
    pages = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = map(int, part.split("-"))
            pages.extend(range(a, b + 1))
        else:
            pages.append(int(part))
    return sorted(set(p for p in pages if 0 <= p < len(doc)))


def list_pdf_layers(pdf_path: Path):
    """Human names of the OCG layers actually used in the file."""
    import pikepdf
    layers = []
    seen = set()
    with pikepdf.open(pdf_path) as pdf:
        for page in pdf.pages:
            try:
                props = page.Resources.Properties
            except Exception:
                continue
            for key in props.keys():
                obj = props[key]
                if hasattr(obj, "get_object"):
                    obj = obj.get_object()
                try:
                    if str(obj.get("/Type")) != "/OCG":
                        continue
                except Exception:
                    continue
                key_s = str(key)
                if key_s in seen:
                    continue
                seen.add(key_s)
                layers.append({"key": key_s, "name": str(obj.get("/Name", key_s))})
    layers.sort(key=lambda layer: layer["name"].lower())
    return layers


def extract_one_layer(pdf_path: Path, ocg_key: str, out_path: Path):
    """
    Write a PDF that keeps one layer, plus anything drawn outside a layer
    (page frames). Same filter as pdf_process.py, for a single layer.
    """
    import pikepdf
    with pikepdf.open(pdf_path) as pdf:
        for page in pdf.pages:
            commands = []
            extract_commands = True
            for operands, operator in pikepdf.parse_content_stream(page):
                op_str = str(operator)
                is_oc_start = (
                    op_str == "BDC"
                    and len(operands) >= 2
                    and str(operands[0]) == "/OC"
                )
                if is_oc_start:
                    extract_commands = str(operands[1]) == ocg_key
                    commands.append([operands, operator])
                    continue
                if op_str == "EMC":
                    commands.append([operands, operator])
                    extract_commands = True
                    continue
                if extract_commands:
                    commands.append([operands, operator])
            page.Contents = pdf.make_stream(pikepdf.unparse_content_stream(commands))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pdf.save(out_path)


def ask_pdf_layers(layers):
    """Two dropdowns. Returns {pattern_key, pattern_name, lines_key, lines_name} or None."""
    import sys
    from collections import Counter
    from PySide6.QtWidgets import (
        QApplication, QComboBox, QDialog, QHBoxLayout, QLabel,
        QPushButton, QVBoxLayout,
    )

    counts = Counter(layer["name"] for layer in layers)

    def label_of(layer):
        if counts[layer["name"]] > 1:
            return f"{layer['name']}  ({layer['key']})"
        return layer["name"]

    class LayerDialog(QDialog):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("Choose layers")
            self.resize(520, 320)
            self.choice = None
            self.pattern_box = QComboBox()
            self.lines_box = QComboBox()
            for layer in layers:
                text = label_of(layer)
                self.pattern_box.addItem(text, layer)
                self.lines_box.addItem(text, layer)

            line_guess = 0
            for i, layer in enumerate(layers):
                n = layer["name"].lower()
                if any(word in n for word in ("grain", "fold", "arrow", "line")):
                    line_guess = i
                    break
            self.pattern_box.setCurrentIndex(0 if line_guess != 0 else min(1, len(layers) - 1))
            self.lines_box.setCurrentIndex(line_guess)

            cont = QPushButton("Continue")
            cont.setObjectName("approve")
            cancel = QPushButton("Cancel")
            cont.clicked.connect(self.finish)
            cancel.clicked.connect(self.reject)
            row = QHBoxLayout()
            row.addStretch(1)
            row.addWidget(cancel)
            row.addWidget(cont)

            hint = QLabel(
                "Select which PDF layers to use.\n\n"
                "• Pattern size layer — cut outlines for the size you want "
                "(often named by size, e.g. “10”, “M”, or “pattern”).\n"
                "• Grain / fold layer — grain lines, fold marks, and arrows "
                "(names may include “grain”, “fold”, “lines”, or “guides”).\n\n"
                "If you’re unsure, keep the suggested defaults and continue."
            )
            hint.setWordWrap(True)

            lay = QVBoxLayout(self)
            lay.addWidget(hint)
            lay.addSpacing(8)
            lay.addWidget(QLabel("Pattern size layer"))
            lay.addWidget(self.pattern_box)
            lay.addWidget(QLabel("Grain / fold layer"))
            lay.addWidget(self.lines_box)
            lay.addStretch(1)
            lay.addLayout(row)

        def finish(self):
            pattern = self.pattern_box.currentData()
            lines = self.lines_box.currentData()
            self.choice = {
                "pattern_key": pattern["key"],
                "pattern_name": pattern["name"],
                "lines_key": lines["key"],
                "lines_name": lines["name"],
            }
            self.accept()

    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setQuitOnLastWindowClosed(False)    
    dlg = LayerDialog()
    fit_dialog_on_screen(dlg)
    if dlg.exec() != QDialog.Accepted:
        return None
    return dlg.choice

def filter_lines_inside_pieces(lines, faces, tol=20.0):
    """
    Drop grain/fold marks that do not sit on a pattern piece.
    The shaft must lie mostly inside the pieces, expanded by tol,
    so a fold drawn on the edge still counts. Arrows are not tested.
    """
    from shapely.geometry import LineString
    from shapely.ops import unary_union

    if not lines or not faces:
        return []
    region = unary_union([f["polygon"] for f in faces]).buffer(tol)
    kept = []
    for obj in lines:
        parts = []
        for a, b in obj.get("shaft", {}).get("segments") or []:
            if dist(a, b) < 1e-9:
                continue
            parts.append(LineString([tuple(a), tuple(b)]))
        if not parts:
            continue
        shaft = unary_union(parts)
        hit = region.intersection(shaft)
        if not hit.is_empty and hit.length >= 0.5 * shaft.length:
            kept.append(obj)
    return kept

def attach_lines_to_selection(selected, lines, tol=20.0):
    """
    Copy each kept grain/fold onto the selected piece it lies on.
    angle_deg is the undirected axis, in [0, 180).
    """
    from shapely.geometry import LineString, Polygon
    from shapely.ops import unary_union

    shafts = []
    for obj in lines or []:
        parts = [
            LineString([tuple(a), tuple(b)])
            for a, b in obj.get("shaft", {}).get("segments") or []
            if dist(a, b) >= 1e-9
        ]
        if parts:
            shafts.append((obj, unary_union(parts)))

    def record(obj):
        segs = []
        for sa, sb in obj.get("shaft", {}).get("segments") or []:
            if dist(sa, sb) < 1e-9:
                continue
            segs.append([
                [float(sa[0]), float(sa[1])],
                [float(sb[0]), float(sb[1])],
            ])

        a = b = None
        if segs:
            # Longest segment defines the grain axis (stable)
            sa, sb = max(segs, key=lambda s: dist(s[0], s[1]))
            a, b = sa, sb
            length = sum(dist(s[0], s[1]) for s in segs)
        else:
            ea, eb = obj["shaft"]["endpoints"]
            a = [float(ea[0]), float(ea[1])]
            b = [float(eb[0]), float(eb[1])]
            length = float(obj["shaft"].get("length") or dist(a, b) or 1.0)

        dx, dy = float(b[0] - a[0]), float(b[1] - a[1])
        seg_len = math.hypot(dx, dy) or 1.0
        if dx < 0 or (abs(dx) < 1e-9 and dy < 0):
            dx, dy = -dx, -dy
            a, b = b, a

        return {
            "type": obj["type"],
            "endpoints": [a, b],
            "direction": [dx / seg_len, dy / seg_len],
            "angle_deg": math.degrees(math.atan2(dy, dx)) % 180.0,
            "length": float(length if length > 0 else seg_len),
            "segments": segs,
        }

    for fab in selected.get("fabrics", []):
        pieces = fab.get("pieces") or []
        regions = []
        for p in pieces:
            p["lines"] = []
            pts = p.get("points") or []
            if len(pts) < 3:
                regions.append(None)
                continue
            poly = Polygon([(float(x), float(y)) for x, y in pts])
            if not poly.is_valid:
                poly = poly.buffer(0)
            regions.append(poly.buffer(tol))
        for obj, shaft in shafts:
            best_i, best_len = None, 0.0
            for i, region in enumerate(regions):
                if region is None:
                    continue
                hit = region.intersection(shaft)
                if hit.is_empty or hit.length < 0.5 * shaft.length:
                    continue
                if hit.length > best_len:
                    best_i, best_len = i, hit.length
            if best_i is not None:
                pieces[best_i]["lines"].append(record(obj))
    return selected

def _reflect_point_across_line(px, py, x1, y1, x2, y2):
    """Reflect point (px, py) across the infinite line through (x1,y1)-(x2,y2)."""
    dx, dy = x2 - x1, y2 - y1
    length2 = dx * dx + dy * dy
    if length2 < 1e-18:
        return px, py
    t = ((px - x1) * dx + (py - y1) * dy) / length2
    proj_x = x1 + t * dx
    proj_y = y1 + t * dy
    return 2.0 * proj_x - px, 2.0 * proj_y - py


def _mirror_polygon_across_edge(poly, x1, y1, x2, y2):
    from shapely.geometry import Polygon
    coords = list(poly.exterior.coords)
    mirrored = [
        _reflect_point_across_line(x, y, x1, y1, x2, y2)
        for x, y in coords
    ]
    mp = Polygon(mirrored)
    if not mp.is_valid:
        mp = mp.buffer(0)
    return mp


def _nearest_parallel_edge(poly, shaft_a, shaft_b, parallel_dot_min=0.92, max_dist=None):
    """
    Build one mirror line for the whole fold side:
    all outer edges parallel + close to the fold shaft, then the line
    through the two farthest endpoints of those edges.
    Returns (x1,y1,x2,y2) or None.
    """
    import math
    from shapely.geometry import LineString, Point

    sx = shaft_b[0] - shaft_a[0]
    sy = shaft_b[1] - shaft_a[1]
    sl = math.hypot(sx, sy) or 1.0
    sux, suy = sx / sl, sy / sl
    mid = Point(
        0.5 * (shaft_a[0] + shaft_b[0]),
        0.5 * (shaft_a[1] + shaft_b[1]),
    )

    minx, miny, maxx, maxy = poly.bounds
    if max_dist is None:
        max_dist = 0.15 * max(maxx - minx, maxy - miny, 1.0)

    coords = list(poly.exterior.coords)
    pts = []
    for i in range(len(coords) - 1):
        x1, y1 = coords[i]
        x2, y2 = coords[i + 1]
        ex, ey = x2 - x1, y2 - y1
        el = math.hypot(ex, ey)
        if el < 1e-9:
            continue
        eux, euy = ex / el, ey / el
        if abs(eux * sux + euy * suy) < parallel_dot_min:
            continue
        d = LineString([(x1, y1), (x2, y2)]).distance(mid)
        if d > max_dist:
            continue
        pts.append((x1, y1))
        pts.append((x2, y2))

    if len(pts) < 2:
        return None

    # Line = segment between the two farthest fold-edge points
    best_i, best_j = 0, 1
    best_d = -1.0
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d = math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1])
            if d > best_d:
                best_d = d
                best_i, best_j = i, j
    if best_d < 1e-9:
        return None
    return (pts[best_i][0], pts[best_i][1], pts[best_j][0], pts[best_j][1])


def _orientation_record_from_fold(fold):
    """Same fields as a grain line; used when the piece has fold but no grain."""
    import math
    eps = fold.get("endpoints") or []
    if len(eps) < 2:
        return None
    a, b = eps[0], eps[1]
    dx = float(b[0] - a[0])
    dy = float(b[1] - a[1])
    length = math.hypot(dx, dy) or 1.0
    if dx < 0 or (abs(dx) < 1e-9 and dy < 0):
        dx, dy = -dx, -dy
    return {
        "type": "grain",
        "derived_from": "fold",
        "endpoints": [[float(a[0]), float(a[1])], [float(b[0]), float(b[1])]],
        "direction": [dx / length, dy / length],
        "angle_deg": math.degrees(math.atan2(dy, dx)) % 180.0,
        "length": float(fold.get("length") or length),
    }

def resolve_piece_lines(selected):
    """
    Line picker only for pieces with more than one grain or more than one fold.
    If no piece needs a choice, returns True immediately (no dialog).
    ...
    """
    import sys
    from PySide6.QtCore import Qt, QPointF
    from PySide6.QtGui import QBrush, QColor, QPainter, QPen, QPolygonF
    from PySide6.QtWidgets import (
        QApplication, QDialog, QFrame, QGraphicsLineItem, QGraphicsPolygonItem,
        QGraphicsScene, QGraphicsView, QHBoxLayout, QLabel, QPushButton, QVBoxLayout,
    )

    # Only pieces that need a choice: 2+ grains or 2+ folds
    entries = []
    for fi, fab in enumerate(selected.get("fabrics") or []):
        for pi, p in enumerate(fab.get("pieces") or []):
            lines = [
                ln for ln in (p.get("lines") or [])
                if ln.get("type") in ("grain", "fold")
            ]
            if not lines:
                continue
            n_grain = sum(1 for ln in lines if ln.get("type") == "grain")
            n_fold = sum(1 for ln in lines if ln.get("type") == "fold")
            if n_grain <= 1 and n_fold <= 1:
                continue
            entries.append((fi, pi, p, lines))

    if not entries:
        return True  # nothing ambiguous → skip this window

    def default_selected_indices(lines):
        """Set of indices selected by default."""
        grains = [(i, ln) for i, ln in enumerate(lines) if ln.get("type") == "grain"]
        folds = [(i, ln) for i, ln in enumerate(lines) if ln.get("type") == "fold"]
        chosen = set()
        if len(grains) == 1:
            chosen.add(grains[0][0])
        elif len(grains) > 1:
            chosen.add(max(grains, key=lambda t: float(t[1].get("length") or 0.0))[0])
        if len(folds) == 1:
            chosen.add(folds[0][0])
        elif len(folds) > 1:
            chosen.add(max(folds, key=lambda t: float(t[1].get("length") or 0.0))[0])
        return chosen

    class LineView(QGraphicsView):
        def __init__(self, scene):
            super().__init__(scene)
            self.setRenderHint(QPainter.RenderHint.Antialiasing)
            self.setFrameShape(QFrame.Shape.NoFrame)
            self.setBackgroundBrush(QColor("#f3f3f3"))
            self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
            self._panning = False
            self._pan_pos = None

        def wheelEvent(self, event):
            factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
            self.scale(factor, factor)

        def mousePressEvent(self, event):
            if event.button() == Qt.MouseButton.LeftButton:
                item = self.itemAt(event.pos())
                if item is not None and getattr(item, "line_key", None) is not None:
                    super().mousePressEvent(event)
                    return
                self._panning = True
                self._pan_pos = event.pos()
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                event.accept()
                return
            super().mousePressEvent(event)

        def mouseMoveEvent(self, event):
            if self._panning and self._pan_pos is not None:
                d = event.pos() - self._pan_pos
                self._pan_pos = event.pos()
                self.horizontalScrollBar().setValue(
                    self.horizontalScrollBar().value() - d.x()
                )
                self.verticalScrollBar().setValue(
                    self.verticalScrollBar().value() - d.y()
                )
                return
            super().mouseMoveEvent(event)

        def mouseReleaseEvent(self, event):
            if self._panning:
                self._panning = False
                self._pan_pos = None
                self.setCursor(Qt.CursorShape.ArrowCursor)
                event.accept()
                return
            super().mouseReleaseEvent(event)

    class ToggleLineItem(QGraphicsLineItem):
        HIT_WIDTH = 28.0

        def __init__(self, x1, y1, x2, y2, line_key, line_type, selected, on_toggle):
            super().__init__(x1, y1, x2, y2)
            self.line_key = line_key
            self.line_type = line_type  # "grain" | "fold"
            self._selected = selected
            self.on_toggle = on_toggle
            self.setAcceptHoverEvents(True)
            self._hovered = False
            self._apply_style()

        def _pen(self, color, width):
            pen = QPen(color)
            pen.setCosmetic(True)
            pen.setWidthF(width)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            return pen

        def _apply_style(self):
            if self.line_type == "grain":
                # selected grain = strong red; idle = pale red
                color = QColor("#c1121f") if self._selected else QColor("#f1a7ad")
            else:
                # selected fold = strong purple; idle = pale purple
                color = QColor("#6a3d9a") if self._selected else QColor("#c5b0d5")
            width = 5.0 if self._selected else (3.5 if self._hovered else 2.0)
            self.setPen(self._pen(color, width))
            self.setZValue(12 if self._selected else (10 if self._hovered else 8))

        def set_selected(self, selected):
            self._selected = selected
            self._apply_style()

        def shape(self):
            from PySide6.QtGui import QPainterPath, QPainterPathStroker
            path = QPainterPath()
            ln = self.line()
            path.moveTo(ln.p1())
            path.lineTo(ln.p2())
            stroker = QPainterPathStroker()
            stroker.setWidth(self.HIT_WIDTH)
            stroker.setCapStyle(Qt.PenCapStyle.RoundCap)
            stroker.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            return stroker.createStroke(path)

        def hoverEnterEvent(self, event):
            self._hovered = True
            self._apply_style()
            super().hoverEnterEvent(event)

        def hoverLeaveEvent(self, event):
            self._hovered = False
            self._apply_style()
            super().hoverLeaveEvent(event)

        def mousePressEvent(self, event):
            if event.button() == Qt.MouseButton.LeftButton:
                self.on_toggle(self.line_key)
                event.accept()
                return
            super().mousePressEvent(event)

    class PickLinesDialog(QDialog):
        def __init__(self, entries):
            super().__init__()
            self.setWindowTitle("Choose grain / fold lines")
            self.resize(1200, 850)
            self.entries = entries
            # key = (entry_index, line_index) → selected?
            self.selected = {}
            self.item_by_key = {}

            for ei, (_fi, _pi, _p, lines) in enumerate(entries):
                for li in default_selected_indices(lines):
                    self.selected[(ei, li)] = True

            self.scene = QGraphicsScene(self)
            self.view = LineView(self.scene)

            def toggle(key):
                ei, li = key
                lines = self.entries[ei][3]
                line_type = (lines[li].get("type") or "grain")

                turning_on = not self.selected.get(key, False)

                if line_type == "grain" and turning_on:
                    # Only one grain active per piece
                    for other_li, other_ln in enumerate(lines):
                        if other_li == li:
                            continue
                        if (other_ln.get("type") or "") != "grain":
                            continue
                        other_key = (ei, other_li)
                        if self.selected.get(other_key, False):
                            self.selected[other_key] = False
                            other_item = self.item_by_key.get(other_key)
                            if other_item is not None:
                                other_item.set_selected(False)

                self.selected[key] = turning_on
                it = self.item_by_key.get(key)
                if it is not None:
                    it.set_selected(turning_on)

            for ei, (fi, pi, p, lines) in enumerate(entries):
                pts = p.get("points") or []
                if len(pts) < 3:
                    continue

                poly = QGraphicsPolygonItem(
                    QPolygonF([QPointF(float(x), float(y)) for x, y in pts])
                )
                fill = QColor("#4c78a8")
                fill.setAlpha(90)
                poly.setBrush(QBrush(fill))
                pen = QPen(QColor(0, 0, 0))
                pen.setCosmetic(True)
                pen.setWidthF(2.0)
                poly.setPen(pen)
                poly.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
                self.scene.addItem(poly)

                for li, ln in enumerate(lines):
                    eps = ln.get("endpoints") or []
                    if len(eps) < 2:
                        continue
                    (x1, y1), (x2, y2) = eps[0], eps[1]
                    key = (ei, li)
                    item = ToggleLineItem(
                        float(x1), float(y1),
                        float(x2), float(y2),
                        key,
                        ln.get("type") or "grain",
                        self.selected.get(key, False),
                        toggle,
                    )
                    self.scene.addItem(item)
                    self.item_by_key[key] = item

            if self.scene.items():
                self.scene.setSceneRect(
                    self.scene.itemsBoundingRect().adjusted(-40, -40, 40, 40)
                )

            hint = QLabel(
                "Some outlines seem to have more than 1 line of the same type. Please choose. "
                "Click a line to mark/unmark it. "
                "Only one grain can be on per piece. "
                "Multiple folds can stay on. "
            )
            hint.setWordWrap(True)

            cont = QPushButton("Continue")
            cont.setObjectName("approve")
            cancel = QPushButton("Cancel")
            cont.clicked.connect(self.accept)
            cancel.clicked.connect(self.reject)
            row = QHBoxLayout()
            row.addStretch(1)
            row.addWidget(cancel)
            row.addWidget(cont)

            lay = QVBoxLayout(self)
            lay.addWidget(hint)
            lay.addWidget(self.view, 1)
            lay.addLayout(row)

        def showEvent(self, event):
            super().showEvent(event)
            self.view.fitInView(
                self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio
            )

        def apply_to_pieces(self):
            for ei, (_fi, _pi, p, lines) in enumerate(self.entries):
                kept = [
                    ln for li, ln in enumerate(lines)
                    if self.selected.get((ei, li), False)
                ]
                p["lines"] = kept

    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setQuitOnLastWindowClosed(False)    
    dlg = PickLinesDialog(entries)
    fit_dialog_on_screen(dlg)
    if dlg.exec() != QDialog.Accepted:
        return False
    dlg.apply_to_pieces()
    return True

def expand_folds_in_selection(selected, parallel_dot_min=0.92):
    """
    For every piece with fold line(s), mirror across the nearest parallel
    outline edge and union. Updates points/segments/area/bbox in place.

    Orientation lines left on the piece:
      - grain present  → keep grain only
      - fold only      → store fold shaft as grain substitute (derived_from=fold)

    Also stores fold_axes: list of [x1,y1,x2,y2] mirror lines used (for display).
    """
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    for fab in selected.get("fabrics", []):
        for p in fab.get("pieces") or []:
            folds = [ln for ln in (p.get("lines") or []) if ln.get("type") == "fold"]
            grains = [ln for ln in (p.get("lines") or []) if ln.get("type") == "grain"]
            pts = p.get("points") or []
            fold_axes = []
            # PDF-faithful outline for text assignment (before mirror)
            if "pre_fold_points" not in p:
                p["pre_fold_points"] = [
                    [float(x), float(y)] for x, y in pts
                ] if pts else []

            if folds and len(pts) >= 3:
                poly = Polygon([(float(x), float(y)) for x, y in pts])
                if not poly.is_valid:
                    poly = poly.buffer(0)

                for fold in folds:
                    eps = fold.get("endpoints") or []
                    if len(eps) < 2:
                        continue
                    edge = _nearest_parallel_edge(
                        poly, eps[0], eps[1], parallel_dot_min=parallel_dot_min,
                    )
                    if edge is None:
                        # Fallback: mirror across the fold shaft itself
                        a, b = eps[0], eps[1]
                        edge = (float(a[0]), float(a[1]), float(b[0]), float(b[1]))
                    x1, y1, x2, y2 = edge
                    fold_axes.append([float(x1), float(y1), float(x2), float(y2)])
                    mirrored = _mirror_polygon_across_edge(poly, x1, y1, x2, y2)
                    poly = unary_union([poly, mirrored])
                    poly = poly.buffer(0.05).buffer(-0.05)
                    if poly.geom_type == "MultiPolygon":
                        poly = max(poly.geoms, key=lambda g: g.area)
                    if not poly.is_valid:
                        poly = poly.buffer(0)

                if not poly.is_empty:
                    if poly.geom_type == "MultiPolygon":
                        poly = max(poly.geoms, key=lambda g: g.area)
                    poly = poly.buffer(0)
                    if poly.geom_type == "MultiPolygon":
                        poly = max(poly.geoms, key=lambda g: g.area)
                    if poly.geom_type == "Polygon" and fold_axes:
                        coords = list(poly.exterior.coords)
                        p["points"] = [(float(x), float(y)) for x, y in coords[:-1]]
                        p["segments"] = [
                            (coords[i], coords[i + 1]) for i in range(len(coords) - 1)
                        ]
                        p["area"] = float(poly.area)
                        p["perimeter"] = float(poly.length)
                        p["bbox"] = tuple(float(v) for v in poly.bounds)
                        p["folded"] = True
                        p["fold_axes"] = fold_axes

            # Orientation for JSON / placement
            if grains:
                p["lines"] = grains
            elif folds:
                orient = []
                for fold in folds:
                    rec = _orientation_record_from_fold(fold)
                    if rec is not None:
                        orient.append(rec)
                p["lines"] = orient
            # else: leave lines as they were (usually empty)

    return selected

def _normalize_name_hint(s: str) -> str:
    import re
    s = (s or "")
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s)
    s = re.sub(r"([A-Za-z])(\d)", r"\1 \2", s)
    s = re.sub(r"(\d)([A-Za-z])", r"\1 \2", s)
    s = s.lower()
    for ch in ("_", "-", ".", "(", ")", "[", "]", "/", "\\"):
        s = s.replace(ch, " ")
    drop = {
        "a0", "a1", "a2", "a3", "a4", "pdf", "print", "shop", "copy",
        "copyshop", "format", "pattern", "pieces", "piece", "layer",
        "assembled", "final",
    }
    return " ".join(p for p in s.split() if p and p not in drop)


def _compact_name(s: str) -> str:
    """Letters+digits only, lower — PDFTitleName vs 'pdf title name'."""
    import re
    return re.sub(r"[^a-z0-9]", "", _normalize_name_hint(s))


def _name_match_score(text: str, hints: list[str]) -> float:
    ct = _compact_name(text)
    if len(ct) < 3:
        return 0.0
    best = 0.0
    for h in hints or []:
        ch = _compact_name(h)
        if len(ch) < 3:
            continue
        if ct == ch or ct in ch or ch in ct:
            best = max(best, 1.0)
            continue
        # token overlap after normalize
        tt = set(_normalize_name_hint(text).split())
        ht = set(_normalize_name_hint(h).split())
        if ht and len(tt & ht) / len(ht) >= 0.5:
            best = max(best, 0.75)
    return best


def detect_piece_text_orientation(piece, text_spans, name_hints=None):
    """
    Spans must already belong to this piece only.

    Garment-up from text is only trusted when the title baseline is
    roughly perpendicular to the grain (label written "across" the piece).
    If text runs along the grain, glyph-up is sideways — return None so
    caller uses grain for the up *axis*.

    Priority:
      1) name match with text ⊥ grain (or no grain)
      2) largest-font with text ⊥ grain (or no grain)
      3) None → grain / default in attach_text_orientation
    """
    name_hints = [h for h in (name_hints or []) if h]

    # Grain unit axis (undirected)
    grain = None
    for line in piece.get("lines") or []:
        if line.get("type") != "grain":
            continue
        d = line.get("direction")
        if d and len(d) >= 2:
            gx, gy = float(d[0]), float(d[1])
        else:
            eps = line.get("endpoints") or []
            if len(eps) < 2:
                continue
            gx = float(eps[1][0]) - float(eps[0][0])
            gy = float(eps[1][1]) - float(eps[0][1])
        gl = math.hypot(gx, gy)
        if gl < 1e-9:
            continue
        grain = (gx / gl, gy / gl)
        break

    candidates = []
    for sp in text_spans or []:
        raw = (sp.get("text") or "").strip()
        if not raw:
            continue
        low = raw.lower()
        if "grainline" in low or "grain line" in low:
            continue
        if "fold / grain" in low:
            continue
        up = sp.get("up") or [0.0, -1.0]
        try:
            ux, uy = float(up[0]), float(up[1])
        except Exception:
            continue
        ul = math.hypot(ux, uy)
        if ul < 1e-9:
            continue
        ux, uy = ux / ul, uy / ul

        d = sp.get("dir") or [1.0, 0.0]
        try:
            dx, dy = float(d[0]), float(d[1])
        except Exception:
            dx, dy = 1.0, 0.0
        dl = math.hypot(dx, dy) or 1.0
        dx, dy = dx / dl, dy / dl

        try:
            size = float(sp.get("size") or 0.0)
        except Exception:
            size = 0.0

        # |dir · grain| low → text written across the piece (good)
        if grain is not None:
            along_grain = abs(dx * grain[0] + dy * grain[1])
            across = 1.0 - along_grain  # 1 = perpendicular, 0 = parallel
        else:
            along_grain = 0.0
            across = 1.0

        candidates.append({
            "text": raw,
            "ux": ux,
            "uy": uy,
            "dx": dx,
            "dy": dy,
            "size": size,
            "name_sc": _name_match_score(raw, name_hints),
            "across": across,
            "along_grain": along_grain,
        })

    if not candidates:
        return None, 0.0, []

    def angle_of(c):
        return math.degrees(math.atan2(c["uy"], c["ux"]))

    # Only trust glyph-up when text is clearly across the grain
    ACROSS_MIN = 0.55  # reject mostly-along-grain titles

    def usable(cands):
        return [c for c in cands if c["across"] >= ACROSS_MIN]

    # 1) Name, across grain
    named = usable([c for c in candidates if c["name_sc"] >= 0.5])
    if named:
        best = max(named, key=lambda c: (c["name_sc"], c["across"], c["size"], len(c["text"])))
        print(
            f"    text-up from name {best['text']!r} across={best['across']:.2f} "
            f"angle={angle_of(best):.1f}",
            flush=True,
        )
        return float(angle_of(best)), min(1.0, 0.7 + 0.3 * best["name_sc"]), [best["text"]]

    # 2) Largest font, across grain
    pool = usable(candidates)
    if pool:
        max_size = max(c["size"] for c in pool)
        min_size = min(c["size"] for c in candidates)
        if max_size > 0.5 and (max_size > min_size * 1.05 or grain is None):
            band = [c for c in pool if c["size"] >= 0.9 * max_size]
            best = max(band, key=lambda c: (c["size"], c["across"], len(c["text"])))
            print(
                f"    text-up from font {best['text']!r} across={best['across']:.2f} "
                f"angle={angle_of(best):.1f}",
                flush=True,
            )
            return float(angle_of(best)), 0.6, [best["text"]]

    # Name exists but only along-grain → do not use glyph-up
    if any(c["name_sc"] >= 0.5 for c in candidates):
        print(
            "    name text present but along grain — defer to grain axis",
            flush=True,
        )
    return None, 0.0, []


def _piece_polygon(piece, prefer_pre_fold=True):
    from shapely.geometry import Polygon
    if prefer_pre_fold and piece.get("pre_fold_points"):
        pts = piece.get("pre_fold_points") or []
    else:
        pts = piece.get("points") or []
    if len(pts) < 3:
        return None
    try:
        poly = Polygon([(float(x), float(y)) for x, y in pts])
        if not poly.is_valid:
            poly = poly.buffer(0)
    except Exception:
        return None
    if poly is None or poly.is_empty:
        return None
    return poly


def assign_spans_to_pieces(pieces, text_spans):
    """
    Each span goes to at most one piece: the containing piece with
    smallest area (tightest outline). No sharing across outlines.
    Returns list of span-lists, parallel to pieces.
    """
    from shapely.geometry import Point

    polys = []
    for piece in pieces:
        poly = _piece_polygon(piece)
        polys.append(poly)

    pools = [[] for _ in pieces]

    for sp in text_spans or []:
        origin = sp.get("origin")
        if not origin or len(origin) < 2:
            continue
        try:
            pt = Point(float(origin[0]), float(origin[1]))
        except Exception:
            continue

        best_i = None
        best_area = float("inf")
        for i, poly in enumerate(polys):
            if poly is None:
                continue
            try:
                # strict inside only — no buffer (avoids stealing neighbors' labels)
                if not poly.contains(pt):
                    continue
            except Exception:
                continue
            a = float(poly.area)
            if a < best_area:
                best_area = a
                best_i = i

        if best_i is not None:
            pools[best_i].append(sp)

    return pools


def attach_text_orientation(selected, text_spans, name_hints=None):
    """
    1) Assign each text span to at most one piece
    2) Per piece: name → largest font → grain ⊥ 90° → default
    """
    name_hints = list(name_hints or [])
    for fab in selected.get("fabrics") or []:
        if not fab.get("directional"):
            continue
        pieces = fab.get("pieces") or []
        pools = assign_spans_to_pieces(pieces, text_spans)

        for piece, pool in zip(pieces, pools):
            print(
                f"  piece src={piece.get('source_piece')} "
                f"assigned_spans={len(pool)} "
                f"sample={[ (s.get('text') or '')[:40] for s in pool[:5] ]!r}",
                flush=True,
            )
            angle, conf, texts = detect_piece_text_orientation(
                piece, pool, name_hints=name_hints,
            )
            source = "text"
            if angle is None or conf < 0.15:
                angle = None
                source = None
                texts = []

            if angle is None:
                grain_dx = grain_dy = None
                for line in piece.get("lines") or []:
                    if line.get("type") != "grain":
                        continue
                    d = line.get("direction")
                    if d and len(d) >= 2:
                        grain_dx, grain_dy = float(d[0]), float(d[1])
                    else:
                        eps = line.get("endpoints") or []
                        if len(eps) >= 2:
                            grain_dx = float(eps[1][0]) - float(eps[0][0])
                            grain_dy = float(eps[1][1]) - float(eps[0][1])
                    if grain_dx is not None and math.hypot(grain_dx, grain_dy) > 1e-9:
                        break
                    grain_dx = grain_dy = None
                if grain_dx is not None:
                    # Garment up along grain axis. Sign is ambiguous (±);
                    # pick the direction closer to page-up (0, -1) as default.
                    gl = math.hypot(grain_dx, grain_dy)
                    gx, gy = grain_dx / gl, grain_dy / gl
                    # page-up in y-down coords
                    if gx * 0.0 + gy * (-1.0) < 0:
                        gx, gy = -gx, -gy
                    angle = math.degrees(math.atan2(gy, gx))
                    source = "grain"
                    conf = 0.25
                    texts = []
                else:
                    angle = -90.0
                    source = "default"
                    conf = 0.0
                    texts = []

            piece["up_angle_deg"] = float(angle)
            piece["up_source"] = source
            piece["up_confidence"] = float(conf)
            piece["up_flipped"] = False
            piece["detected_text"] = list(texts)
            print(
                f"  orient piece src={piece.get('source_piece')} "
                f"up={angle:.1f}° source={source} conf={conf:.2f} "
                f"texts={texts[:3]!r}",
                flush=True,
            )

def _is_piece_number_text(text: str) -> bool:
    t = (text or "").strip()
    if not t or len(t) > 4:
        return False
    # 3, 13, A, A1, 2a
    if t.isdigit():
        return True
    if len(t) <= 3 and any(c.isdigit() for c in t) and t.replace(" ", "").isalnum():
        return True
    if len(t) == 1 and t.isalpha():
        return True
    return False


def identity_spans_for_overlay(spans, name_hints=None, max_short_len=32):
    """
    Lean labels for UI:
      - best PDF-name match(es), plus a piece number if any
      - else largest-font short label(s) + number if any
      - else number only if fonts are uniform
    """
    name_hints = name_hints or []
    cands = []
    for sp in spans or []:
        raw = (sp.get("text") or "").strip()
        if not raw:
            continue
        low = raw.lower()
        if "grainline" in low or "fold / grain" in low:
            continue
        try:
            size = float(sp.get("size") or 0.0)
        except Exception:
            size = 0.0
        cands.append({
            "sp": sp,
            "text": raw,
            "size": size,
            "name_sc": _name_match_score(raw, name_hints),
            "is_num": _is_piece_number_text(raw),
            "short": len(raw) <= max_short_len,
        })
    if not cands:
        return []

    out = []
    named = [c for c in cands if c["name_sc"] >= 0.5]
    nums = [c for c in cands if c["is_num"]]

    if named:
        best_name = max(named, key=lambda c: (c["name_sc"], c["size"], len(c["text"])))
        out.append(best_name["sp"])
        if nums:
            best_num = max(nums, key=lambda c: (c["size"], -len(c["text"])))
            out.append(best_num["sp"])
        return out

    sizes = [c["size"] for c in cands]
    max_size = max(sizes)
    min_size = min(sizes)
    uniform = max_size <= min_size * 1.05 + 1e-6

    if not uniform and max_size > 0.5:
        band = [c for c in cands if c["size"] >= 0.9 * max_size and c["short"] and not c["is_num"]]
        if not band:
            band = [c for c in cands if c["size"] >= 0.9 * max_size and c["short"]]
        if band:
            best = max(band, key=lambda c: (c["size"], len(c["text"])))
            out.append(best["sp"])
        if nums:
            best_num = max(nums, key=lambda c: (c["size"], -len(c["text"])))
            if not out or best_num["sp"] is not out[0]:
                out.append(best_num["sp"])
        return out

    # Uniform font → number only
    if nums:
        best_num = max(nums, key=lambda c: (c["size"], -len(c["text"])))
        return [best_num["sp"]]
    return []

def add_span_text_items(scene, spans, transform_xy, z=8):
    """
    Decorative text overlays. transform_xy(x, y) -> (x', y') in scene coords.
    Optional: transform also rotates dir for approximate glyph angle.
    """
    from PySide6.QtCore import Qt, QPointF
    from PySide6.QtGui import QBrush, QColor, QFont
    from PySide6.QtWidgets import QGraphicsSimpleTextItem

    for sp in spans or []:
        text = (sp.get("text") or "").strip()
        if not text:
            continue
        origin = sp.get("origin")
        if not origin or len(origin) < 2:
            continue
        try:
            x0, y0 = float(origin[0]), float(origin[1])
            x1, y1 = transform_xy(x0, y0)
        except Exception:
            continue
        item = QGraphicsSimpleTextItem(text)
        item.setBrush(QBrush(QColor("#1a1a1a")))
        font = item.font()
        font.setBold(False)
        # scene units ≈ PDF units; clamp so zoom still readable
        try:
            pt = float(sp.get("size") or 10.0)
        except Exception:
            pt = 10.0
        font.setPointSizeF(max(6.0, min(pt, 28.0)))
        item.setFont(font)
        item.setZValue(z)
        item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        # Rotate with text direction if present (PDF y-down → Qt y-down similar)
        d = sp.get("dir") or [1.0, 0.0]
        try:
            dx, dy = float(d[0]), float(d[1])
            if sp.get("_dir_scene"):
                dx, dy = float(sp["_dir_scene"][0]), float(sp["_dir_scene"][1])
            ang = math.degrees(math.atan2(dy, dx))
        except Exception:
            ang = 0.0

        br = item.boundingRect()
        # Rotate about glyph center so angled/upside-down text stays on origin
        item.setTransformOriginPoint(br.center())
        item.setPos(x1 - br.width() / 2.0, y1 - br.height() / 2.0)
        item.setRotation(ang)
        scene.addItem(item)

def review_piece_orientations(selected, text_spans=None, name_hints=None):
    """
    Directional fabrics: show cut outlines with UP arrow (arrowhead = up).
    Overlay assigned lines-layer text on each piece. Click to rotate 90°.
    Returns False if cancelled.
    """
    import sys
    from PySide6.QtCore import Qt, QLineF, QPointF
    from PySide6.QtGui import QBrush, QColor, QPainter, QPen, QPolygonF
    from PySide6.QtWidgets import (
        QApplication, QDialog, QFrame, QGraphicsLineItem, QGraphicsPolygonItem,
        QGraphicsScene, QGraphicsView, QHBoxLayout, QLabel, QPushButton, QVBoxLayout,
    )
    from shapely.geometry import Polygon
    from shapely.affinity import translate as shp_translate, rotate as shp_rotate

    jobs = []
    for fab in selected.get("fabrics") or []:
        if not fab.get("directional"):
            continue
        pieces = [p for p in (fab.get("pieces") or []) if len(p.get("points") or []) >= 3]
        if pieces:
            jobs.append((fab, pieces))
    if not jobs:
        return True

    def add_up_arrow(scene, cx, cy, length, color="#e31a1c"):
        """Vertical arrow; head points screen-up (negative Y)."""
        pen = QPen(QColor(color))
        pen.setCosmetic(True)
        pen.setWidthF(3.0)
        top = cy - length * 0.45
        bot = cy + length * 0.35
        shaft = QGraphicsLineItem(QLineF(cx, bot, cx, top))
        shaft.setPen(pen)
        shaft.setZValue(5)
        shaft.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        scene.addItem(shaft)
        head_len = max(14.0, length * 0.22)
        head = QGraphicsPolygonItem(QPolygonF([
            QPointF(cx, top - head_len * 0.15),
            QPointF(cx - head_len * 0.45, top + head_len * 0.85),
            QPointF(cx + head_len * 0.45, top + head_len * 0.85),
        ]))
        head.setBrush(QBrush(QColor(color)))
        head.setPen(QPen(Qt.PenStyle.NoPen))
        head.setZValue(6)
        head.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        scene.addItem(head)

    class OrientView(QGraphicsView):
        def __init__(self, scene):
            super().__init__(scene)
            self.setRenderHint(QPainter.RenderHint.Antialiasing)
            self.setFrameShape(QFrame.Shape.NoFrame)
            self.setBackgroundBrush(QColor("#f3f3f3"))
            self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
            self._panning = False
            self._pan = None

        def wheelEvent(self, e):
            f = 1.15 if e.angleDelta().y() > 0 else 1 / 1.15
            self.scale(f, f)

        def mousePressEvent(self, e):
            if e.button() == Qt.MouseButton.LeftButton:
                it = self.itemAt(e.pos())
                if it is not None and getattr(it, "_piece", None) is not None:
                    super().mousePressEvent(e)
                    return
                self._panning = True
                self._pan = e.pos()
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                e.accept()
                return
            super().mousePressEvent(e)

        def mouseMoveEvent(self, e):
            if self._panning and self._pan is not None:
                d = e.pos() - self._pan
                self._pan = e.pos()
                self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - d.x())
                self.verticalScrollBar().setValue(self.verticalScrollBar().value() - d.y())
                return
            super().mouseMoveEvent(e)

        def mouseReleaseEvent(self, e):
            if self._panning:
                self._panning = False
                self._pan = None
                self.setCursor(Qt.CursorShape.ArrowCursor)
                e.accept()
                return
            super().mouseReleaseEvent(e)

    class OrientDialog(QDialog):
        def __init__(self, fab, pieces, span_pools, name_hints=None):
            super().__init__()
            self._fab = fab
            self._pieces = pieces
            self._span_pools = span_pools
            self._name_hints = name_hints or []
            self.setWindowTitle(f"Orientation – {fab.get('name', 'fabric')} (directional)")
            self.resize(1100, 750)

            self._scene = QGraphicsScene(self)
            self._view = OrientView(self._scene)

            hint = QLabel(
                f"“{fab.get('name', '')}” is directional — same garment UP on every piece.\n"
                "Arrowhead = UP. Click a piece to rotate 90°. Drag empty area to pan, wheel to zoom."
            )
            hint.setWordWrap(True)
            cont = QPushButton("Continue")
            cont.setObjectName("approve")
            cancel = QPushButton("Cancel")
            cont.clicked.connect(self.accept)
            cancel.clicked.connect(self.reject)
            row = QHBoxLayout()
            row.addStretch(1)
            row.addWidget(cancel)
            row.addWidget(cont)
            lay = QVBoxLayout(self)
            lay.addWidget(hint)
            lay.addWidget(self._view, 1)
            lay.addLayout(row)

            self._rebuild_scene()

        def _rebuild_scene(self):
            self._scene.clear()
            gap = 50.0
            cursor_x = 0.0
            row_y = 0.0
            row_h = 0.0

            class PiecePoly(QGraphicsPolygonItem):
                def __init__(self, piece, poly_pts, on_flip):
                    super().__init__(
                        QPolygonF([QPointF(float(x), float(y)) for x, y in poly_pts])
                    )
                    self._piece = piece
                    self._on_flip = on_flip
                    fill = QColor("#4c78a8")
                    fill.setAlpha(140)
                    self.setBrush(QBrush(fill))
                    pen = QPen(QColor(0, 0, 0))
                    pen.setCosmetic(True)
                    pen.setWidthF(2.0)
                    self.setPen(pen)
                    self.setAcceptedMouseButtons(Qt.MouseButton.LeftButton)
                    self.setZValue(1)

                def mousePressEvent(self, e):
                    if e.button() != Qt.MouseButton.LeftButton:
                        return super().mousePressEvent(e)
                    ang = self._piece.get("up_angle_deg")
                    if ang is None:
                        ang = -90.0
                    ang = (float(ang) + 90.0) % 360.0
                    if ang > 180.0:
                        ang -= 360.0
                    self._piece["up_angle_deg"] = ang
                    self._piece["up_source"] = "user"
                    # optional: count clicks
                    self._piece["up_rotate_quarter_turns"] = int(
                        self._piece.get("up_rotate_quarter_turns") or 0
                    ) + 1
                    self._on_flip()  # rebuild scene (rename later if you want)
                    e.accept()

            for p in self._pieces:
                pts = p.get("points") or []
                try:
                    poly = Polygon([(float(x), float(y)) for x, y in pts])
                    if not poly.is_valid:
                        poly = poly.buffer(0)
                except Exception:
                    continue
                if poly.is_empty:
                    continue

                ang = p.get("up_angle_deg")
                if ang is None:
                    ang = -90.0
                # Rotate so PDF-up becomes screen-up (angle -90° in scene)
                rot = -90.0 - float(ang)
                poly = shp_rotate(poly, rot, origin="centroid", use_radians=False)

                minx, miny, maxx, maxy = poly.bounds
                w, h = maxx - minx, maxy - miny
                if cursor_x > 0 and cursor_x + w > 4500:
                    row_y += row_h + gap
                    cursor_x = 0.0
                    row_h = 0.0
                moved = shp_translate(poly, xoff=cursor_x - minx, yoff=row_y - miny)
                poly_pts = list(moved.exterior.coords)
                cx = sum(pt[0] for pt in poly_pts) / len(poly_pts)
                cy = sum(pt[1] for pt in poly_pts) / len(poly_pts)
                diag = math.hypot(w, h) or 100.0

                self._scene.addItem(PiecePoly(p, poly_pts, self._rebuild_scene))
                add_up_arrow(self._scene, cx, cy, 0.28 * diag)

                # Lines-layer text: same rotate-about-centroid + translate as the piece
                try:
                    pi = self._pieces.index(p)
                    raw_spans = self._span_pools[pi] if pi < len(self._span_pools) else []
                except Exception:
                    raw_spans = []
                raw_spans = identity_spans_for_overlay(
                    raw_spans, name_hints=self._name_hints
                )
                try:
                    pts0 = p.get("points") or []
                    poly0 = Polygon([(float(x), float(y)) for x, y in pts0])
                    if not poly0.is_valid:
                        poly0 = poly0.buffer(0)
                    ox = float(poly0.centroid.x)
                    oy = float(poly0.centroid.y)
                except Exception:
                    ox = oy = 0.0
                rot = -90.0 - float(ang)
                rad = math.radians(rot)
                cos_r, sin_r = math.cos(rad), math.sin(rad)
                # shapely rotate is CCW around centroid; then translate by (cursor_x - minx, row_y - miny)
                # minx/miny are bounds *after* rotate — already computed above as minx, miny
                tx = cursor_x - minx
                ty = row_y - miny

                def transform_xy(x, y, _ox=ox, _oy=oy, _c=cos_r, _s=sin_r, _tx=tx, _ty=ty):
                    # CCW around original centroid, then shift into layout cell
                    dx, dy = float(x) - _ox, float(y) - _oy
                    xr = _ox + _c * dx - _s * dy
                    yr = _oy + _s * dx + _c * dy
                    return xr + _tx, yr + _ty

                scene_spans = []
                for sp in raw_spans:
                    sp2 = dict(sp)
                    d = sp.get("dir") or [1.0, 0.0]
                    try:
                        dx, dy = float(d[0]), float(d[1])
                        # rotate direction by same rot
                        rdx = cos_r * dx - sin_r * dy
                        rdy = sin_r * dx + cos_r * dy
                        sp2["_dir_scene"] = [rdx, rdy]
                    except Exception:
                        pass
                    scene_spans.append(sp2)
                add_span_text_items(self._scene, scene_spans, transform_xy, z=8)

                cursor_x += w + gap
                row_h = max(row_h, h)

            if self._scene.items():
                self._scene.setSceneRect(
                    self._scene.itemsBoundingRect().adjusted(-40, -40, 40, 40)
                )
            try:
                self._view.fitInView(
                    self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio
                )
            except Exception:
                pass

        def showEvent(self, event):
            super().showEvent(event)
            try:
                self._view.fitInView(
                    self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio
                )
            except Exception:
                pass

    app = QApplication.instance() or QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    app.setStyle("Fusion")
    for fab, pieces in jobs:
        pools = assign_spans_to_pieces(pieces, text_spans or [])
        dlg = OrientDialog(fab, pieces, pools, name_hints=name_hints)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return False
    return True

def preview_final_pieces(selected, text_spans=None, name_hints=None):
    """
    Show final cut outlines (after folds), one fabric at a time.

    Returns
    -------
    True   – user continued through all fabrics
    False  – Cancel
    "back" – user wants to change selection before placement
    """
    import sys
    from PySide6.QtCore import Qt, QPointF
    from PySide6.QtGui import QBrush, QColor, QPainter, QPen, QPolygonF
    from PySide6.QtWidgets import (
        QApplication, QDialog, QFrame, QGraphicsPolygonItem, QGraphicsLineItem,
        QGraphicsScene, QGraphicsView, QHBoxLayout, QLabel, QPushButton, QVBoxLayout,
    )
    from shapely.geometry import Polygon
    from shapely.affinity import translate

    fabrics = selected.get("fabrics", [])
    if not fabrics:
        return True

    class PreviewView(QGraphicsView):
        def __init__(self, scene, on_view_changed=None):
            super().__init__(scene)
            self.on_view_changed = on_view_changed
            self.setRenderHint(QPainter.RenderHint.Antialiasing)
            self.setFrameShape(QFrame.Shape.NoFrame)
            self.setBackgroundBrush(QColor("#f3f3f3"))
            self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
            self._panning = False
            self._pan_pos = None

        def _notify(self):
            if self.on_view_changed is not None:
                self.on_view_changed()

        def wheelEvent(self, event):
            factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
            self.scale(factor, factor)
            self._notify()

        def scrollContentsBy(self, dx, dy):
            super().scrollContentsBy(dx, dy)
            self._notify()

        def mousePressEvent(self, event):
            if event.button() == Qt.MouseButton.LeftButton:
                self._panning = True
                self._pan_pos = event.pos()
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                event.accept()
                return
            super().mousePressEvent(event)

        def mouseMoveEvent(self, event):
            if self._panning and self._pan_pos is not None:
                d = event.pos() - self._pan_pos
                self._pan_pos = event.pos()
                self.horizontalScrollBar().setValue(
                    self.horizontalScrollBar().value() - d.x()
                )
                self.verticalScrollBar().setValue(
                    self.verticalScrollBar().value() - d.y()
                )
                return
            super().mouseMoveEvent(event)

        def mouseReleaseEvent(self, event):
            if self._panning:
                self._panning = False
                self._pan_pos = None
                self.setCursor(Qt.CursorShape.ArrowCursor)
                event.accept()
                return
            super().mouseReleaseEvent(event)

    class PreviewDialog(QDialog):
        def __init__(self, fab, fi, n_fabrics, text_spans=None, name_hints=None):
            super().__init__()
            name = fab.get("name") or f"fabric_{fi}"
            text_spans = text_spans or []
            name_hints = name_hints or []
            pieces_list = [p for p in (fab.get("pieces") or []) if len(p.get("points") or []) >= 3]
            span_pools = assign_spans_to_pieces(pieces_list, text_spans)
            self.setWindowTitle(
                f"Final cut outlines – {name}  ({fi + 1}/{n_fabrics})"
            )
            self.resize(1200, 850)

            self.scene = QGraphicsScene(self)
            self.view = PreviewView(self.scene, on_view_changed=None)

            gap = 40.0
            cursor_x = 0.0
            row_y = 0.0
            row_h = 0.0
            max_row_w = 0.0
            placed = []

            idx = 0
            for p in fab.get("pieces") or []:
                pts = p.get("points") or []
                if len(pts) < 3:
                    continue
                poly = Polygon([(float(x), float(y)) for x, y in pts])
                if not poly.is_valid:
                    poly = poly.buffer(0)
                if poly.is_empty:
                    continue
                if poly.geom_type == "MultiPolygon":
                    poly = max(poly.geoms, key=lambda g: g.area)
                if poly.geom_type != "Polygon":
                    continue

                minx, miny, maxx, maxy = poly.bounds
                w = maxx - minx
                h = maxy - miny
                if cursor_x > 0 and cursor_x + w > 5000:
                    row_y += row_h + gap
                    cursor_x = 0.0
                    row_h = 0.0

                dx = cursor_x - minx
                dy = row_y - miny
                moved = translate(poly, xoff=dx, yoff=dy)
                copies = int(p.get("copies") or 1)
                label = f"{idx + 1}  ×{copies}"
                if p.get("folded"):
                    label += "  fold"
                cx, cy = label_point_inside(moved, tolerance=5.0)

                # Translate fold axes into the same layout space
                axes = []
                for ax in (p.get("fold_axes") or []):
                    if len(ax) >= 4:
                        axes.append([
                            float(ax[0]) + dx, float(ax[1]) + dy,
                            float(ax[2]) + dx, float(ax[3]) + dy,
                        ])

                placed.append((moved, label, cx, cy, axes))

                # Identity text from lines layer (pre-fold assignment)
                try:
                    pool_i = pieces_list.index(p)
                    raw = span_pools[pool_i] if pool_i < len(span_pools) else []
                except Exception:
                    raw = []
                id_spans = identity_spans_for_overlay(raw, name_hints=name_hints)

                def transform_xy(x, y, _dx=dx, _dy=dy):
                    return float(x) + _dx, float(y) + _dy

                add_span_text_items(self.scene, id_spans, transform_xy, z=9)

                cursor_x += w + gap
                row_h = max(row_h, h)
                max_row_w = max(max_row_w, cursor_x)
                idx += 1

            colour = QColor("#4c78a8")
            colour.setAlpha(160)
            for moved, label, cx, cy, axes in placed:
                pts = list(moved.exterior.coords)
                item = QGraphicsPolygonItem(
                    QPolygonF([QPointF(x, y) for x, y in pts])
                )
                item.setBrush(QBrush(colour))
                pen = QPen(QColor(0, 0, 0))
                pen.setCosmetic(True)
                pen.setWidthF(2.0)
                item.setPen(pen)
                item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
                self.scene.addItem(item)

                # Dashed fold axis
                if axes:
                    fold_pen = QPen(QColor("#9b59b6"))  # purple, same family as fold marks
                    fold_pen.setCosmetic(True)
                    fold_pen.setWidthF(2.0)
                    fold_pen.setStyle(Qt.PenStyle.DashLine)
                    for x1, y1, x2, y2 in axes:
                        line = QGraphicsLineItem(x1, y1, x2, y2)
                        line.setPen(fold_pen)
                        line.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
                        self.scene.addItem(line)

                from PySide6.QtWidgets import QGraphicsSimpleTextItem
                text_item = QGraphicsSimpleTextItem(label)
                text_item.setBrush(QBrush(QColor("#1f6feb")))
                font = text_item.font()
                font.setBold(True)
                font.setPointSize(11)
                text_item.setFont(font)
                text_item.setZValue(20)
                text_item.setFlag(
                    text_item.GraphicsItemFlag.ItemIgnoresTransformations, True
                )
                br = text_item.boundingRect()
                text_item.setPos(cx - br.width() / 2.0, cy - br.height() / 2.0)
                self.scene.addItem(text_item)

            if placed:
                self.scene.setSceneRect(
                    -40, -40, max_row_w + 80, row_y + row_h + 80
                )

            self.went_back = False

            cont_text = (
                "Continue" if fi + 1 < n_fabrics else "Continue to placement"
            )
            cont = QPushButton(cont_text)
            cont.setObjectName("approve")
            back = QPushButton("Back")
            cancel = QPushButton("Cancel")
            cont.clicked.connect(self.accept)
            back.clicked.connect(self.go_back)
            cancel.clicked.connect(self.reject)
            row = QHBoxLayout()
            row.addWidget(back)
            row.addStretch(1)
            row.addWidget(cancel)
            row.addWidget(cont)

            hint = QLabel(
                f"Fabric “{name}” ({fi + 1}/{n_fabrics}).\n"
                "These are the selected outlines after folds.\n"
                "Would you like to go back and change anything before placement?\n"
                "Dashed purple line = fold axis. Drag to pan, wheel to zoom."
            )
            hint.setWordWrap(True)

            lay = QVBoxLayout(self)
            lay.addWidget(hint)
            lay.addWidget(self.view, 1)
            lay.addLayout(row)

        def showEvent(self, event):
            super().showEvent(event)
            try:
                self.view.fitInView(
                    self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio
                )
            except Exception as e:
                print(f"  preview fitInView: {e}", flush=True)

        def go_back(self):
            self.went_back = True
            self.reject()              

    app = QApplication.instance() or QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    app.setStyle("Fusion")

    n = len(fabrics)
    fi = 0
    while fi < n:
        print(f"  preview: build dialog fabric {fi + 1}/{n}…", flush=True)
        dlg = PreviewDialog(
            fabrics[fi], fi, n,
            text_spans=text_spans, name_hints=name_hints,
        )

        # fit_dialog_on_screen has native-crashed on Windows; skip for stability
        print("  preview: skip fit_dialog_on_screen", flush=True)

        app = QApplication.instance()
        print(
            f"  preview: screens={len(app.screens()) if app else 'no-app'} "
            f"primary={app.primaryScreen() if app else None} "
            f"quitOnLast={app.quitOnLastWindowClosed() if app else None}",
            flush=True,
        )
        print("  preview: before exec", flush=True)
        result = dlg.exec()
        print(
            f"  preview: after exec result={int(result)} "
            f"went_back={getattr(dlg, 'went_back', None)}",
            flush=True,
        )
        if result == QDialog.DialogCode.Accepted:
            fi += 1
            continue
        if getattr(dlg, "went_back", False):
            if fi > 0:
                fi -= 1  # previous fabric in multi-fabric preview
                continue
            return "back"  # first fabric → change selection upstream
        return False  # Cancel
    return True

def show_landing_and_pick_pdf() -> Path | None:
    """
    Landing page with short instructions, then a PDF file dialog.
    Returns the chosen Path, or None if the user cancels.
    """
    import sys
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import (
        QApplication,
        QDialog,
        QFileDialog,
        QHBoxLayout,
        QLabel,
        QPushButton,
        QVBoxLayout,
    )

    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setQuitOnLastWindowClosed(False)    

    class LandingDialog(QDialog):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("Sewing Pattern Layout")
            self.setMinimumWidth(480)
            self.chosen: Path | None = None

            title = QLabel("Sewing Pattern Layout")
            title.setStyleSheet("font-size: 20px; font-weight: bold;")

            body = QLabel(
                "<p>This app reads a sewing-pattern <b>PDF</b>, finds the cut "
                "outlines, and packs them onto fabric.</p>"
                "<p><b>What you’ll do:</b></p>"
                "<ol>"
                "<li>Choose the pattern PDF.</li>"
                "<li>Pick the <b>pattern</b> layer and the <b>grain/fold</b> layer.</li>"
                "<li>Select the pieces you need (and copies).</li>"
                "<li>Confirm grain / fold lines if asked.</li>"
                "<li>Review the layout image when packing finishes.</li>"
                "</ol>"
                "<p>Outputs (JSON + layout PNG) are written next to the PDF "
                "in a <code>debug_outline</code> folder.</p>"
            )
            body.setWordWrap(True)
            body.setTextFormat(Qt.TextFormat.RichText)

            btn_open = QPushButton("Choose PDF…")
            btn_open.setDefault(True)
            btn_open.setMinimumHeight(36)
            btn_quit = QPushButton("Quit")

            btn_open.clicked.connect(self._on_open)
            btn_quit.clicked.connect(self.reject)

            row = QHBoxLayout()
            row.addStretch(1)
            row.addWidget(btn_quit)
            row.addWidget(btn_open)

            lay = QVBoxLayout(self)
            lay.addWidget(title)
            lay.addWidget(body)
            lay.addSpacing(12)
            lay.addLayout(row)

        def _on_open(self):
            path, _ = QFileDialog.getOpenFileName(
                self,
                "Choose pattern PDF",
                "",
                "PDF files (*.pdf);;All files (*.*)",
            )
            if not path:
                return
            self.chosen = Path(path)
            self.accept()

    dlg = LandingDialog()
    fit_dialog_on_screen(dlg)
    if dlg.exec() != QDialog.DialogCode.Accepted:
        return None
    return dlg.chosen

def main():
    parser = argparse.ArgumentParser(
        description="Choose layers, assemble pages, then debug steps 1–5 + UI"
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=None,
        help="Pattern PDF (if omitted, a file dialog is shown)",
    )
    parser.add_argument("--pages", type=str, default=None, help="e.g. 0-3 or 0,2")
    parser.add_argument("--overlap", type=float, default=0.0)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--min-seg-length", type=float, default=2.0)
    parser.add_argument("--max-extension", type=float, default=15.0)
    parser.add_argument("--join-radius", type=float, default=3.0)
    parser.add_argument("--path-snap-radius", type=float, default=2.0)
    parser.add_argument("--snap-tol", type=float, default=0.1)
    parser.add_argument("--min-face-area", type=float, default=400.0)
    parser.add_argument("--min-segments-merge", type=int, default=1500,
        help="Run step 1.5 only if segment count >= this (default 1500)",
    )    
    args = parser.parse_args()

    # Keep process alive across successive modal dialogs (Windows-critical)
    import sys
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    app.setStyle("Fusion")
    print(
        f"  Qt app ready, screens={len(app.screens())}, "
        f"quitOnLastWindowClosed={app.quitOnLastWindowClosed()}",
        flush=True,
    )

    if args.pdf is None or not args.pdf.is_file():
        chosen = show_landing_and_pick_pdf()
        if chosen is None:
            raise SystemExit("No PDF chosen")
        args.pdf = chosen

    if not args.pdf.is_file():
        raise SystemExit(f"PDF not found: {args.pdf}")

    out_dir = args.out_dir or (args.pdf.parent / "debug_outline")
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.pdf.stem}_assembled"

    layers = list_pdf_layers(args.pdf)
    if not layers:
        raise SystemExit(f"No layers found in {args.pdf.name}")
    print("Layers:")
    for layer in layers:
        print(f"  {layer['name']}  ({layer['key']})")

    choice = ask_pdf_layers(layers)
    if not choice:
        raise SystemExit("Layer selection cancelled")
    print(f"Pattern layer : {choice['pattern_name']}")
    print(f"Lines layer   : {choice['lines_name']}")

    pattern_path = out_dir / "layer_pattern.pdf"
    lines_path = out_dir / "layer_lines.pdf"
    extract_one_layer(args.pdf, choice["pattern_key"], pattern_path)
    extract_one_layer(args.pdf, choice["lines_key"], lines_path)
    print(f"Wrote {pattern_path.name} and {lines_path.name}")

    pattern_doc = fitz.open(pattern_path)
    instr_doc = fitz.open(lines_path)
    pat_pages = parse_page_spec(args.pages, pattern_doc)
    line_pages = parse_page_spec(args.pages, instr_doc)
    if not pat_pages:
        raise SystemExit("No valid pattern pages")
    if not line_pages:
        raise SystemExit("No valid lines pages")

    print(f"PDF           : {args.pdf}")
    print(f"Pages         : {pat_pages}")
    print(f"Out dir       : {out_dir}")

    # ----- assemble both PDFs into one canvas -----
    print("\n=== Assembly layout (shared) ===")
    layout = compute_assembly_layout(
        pattern_doc, pat_pages,
        instr_doc, line_pages,
        overlap=args.overlap,
    )

    print("\n=== Assembling pattern pages ===")
    assembled_pat = assemble_pages_with_layout(pattern_doc, pat_pages, layout)
    page = AssembledPage(
        assembled_pat["paths"],
        assembled_pat["global_rect"],
        text_spans=assembled_pat.get("text_spans") or [],
    )
    print(f"  pattern text spans: {len(page.text_spans)}", flush=True)

    print("\n=== Assembling lines / instructions pages ===")
    assembled_lines = assemble_pages_with_layout(instr_doc, line_pages, layout)
    page_lines = AssembledPage(
        assembled_lines["paths"],
        assembled_lines["global_rect"],
        text_spans=assembled_lines.get("text_spans") or [],
    )
    print(f"  lines text spans: {len(page_lines.text_spans)}", flush=True)

    print("\n=== LINES – grain / fold ===")
    lines = step_lines_detect(
        page_lines, out_dir, stem, assembled=assembled_lines,
    )

    # ----- STEP 1 -----
    print("\n=== STEP 1 – read paths ===")
    records, all_segments = step1_read_and_draw(
        page,
        out_dir=out_dir,
        stem=stem,
        min_segment_length=args.min_seg_length,
    )
    print(f"  paths={len(records)}  segments={len(all_segments)}")

    # ----- STEP 1.5 -----
    print("\n=== STEP 1.5 – merge + simplify (if dense) ===")
    records, all_segments = step1_5_merge_and_simplify(
        records,
        out_dir=out_dir,
        stem=stem,
        min_segments_for_merge=getattr(args, "min_segments_merge", 1500),
    )
    print(f"  paths={len(records)}  segments={len(all_segments)}")

    # ----- STEP 2 -----
    print("\n=== STEP 2 – extend ===")
    ext_records, ext_segments, applied, hit_points = step2_extend_to_first_hit(
        records,
        out_dir=out_dir,
        stem=stem,
        max_extension=args.max_extension,
    )
    print(f"  extended_ends={len(applied)}  hit_points={len(hit_points)}")

    # ----- STEP 3 -----
    print("\n=== STEP 3 – junctions ===")
    junc_records, junc_segments = step3_snap_open_to_hits(
        ext_records,
        applied,
        hit_points,
        out_dir=out_dir,
        stem=stem,
        join_radius=args.join_radius,
        path_snap_radius=args.path_snap_radius,
    )
    print(f"  segments={len(junc_segments)}")

    # ----- STEP 4 -----
    print("\n=== STEP 4 – snap + union ===")
    noded, noded_segments = step4_snap_and_union(
        junc_records,
        out_dir=out_dir,
        stem=stem,
        snap_tol=args.snap_tol,
    )
    print(f"  noded segments={len(noded_segments)}")

    # ----- STEP 5 -----
    print("\n=== STEP 5 – polygonize ===")
    faces = step5_polygonize(
        noded, out_dir, stem, min_face_area=args.min_face_area,
    )
    print(f"  faces={len(faces)}")

    print("\n=== STEP 5b – length options from lines layer ===")
    faces = split_faces_with_lines_layer_options(
        faces,
        page_lines,
        lines,  # grain/fold already detected
        out_dir=out_dir,
        stem=stem,
        min_face_area=args.min_face_area,
    )
    print(f"  faces after options={len(faces)}")

    faces_per_piece = group_faces_into_pieces(faces)
    print(f"  pieces={len(faces_per_piece)}")
    for pi, fl in faces_per_piece:
        print(f"    piece {pi}: {len(fl)} face(s)")

    raw_n = len(lines)
    lines = filter_lines_inside_pieces(lines, faces, tol=20.0)
    print(f"  lines inside pieces: {len(lines)}/{raw_n}")
    _draw_lines_debug(
        page_lines, lines, out_dir / f"{stem}_lines.png", assembled=assembled_lines,
    )
    with open(out_dir / f"{stem}_lines_summary.txt", "a", encoding="utf-8") as f:
        f.write(f"\nKept inside a pattern piece: {len(lines)}/{raw_n}  tol=20\n")
        for i, obj in enumerate(lines):
            f.write(
                f"  kept [{i}] {obj['type']}  "
                f"endpoints={obj['shaft']['endpoints']}\n"
            )        

    while True:
        print("\n=== Interactive face selection ===")
        print("Hover highlights a piece. Click selects it.")
        print("Click again toggles an inner face. Alt-click drops the piece.")
        print("Drag empty background to pan. Wheel to zoom.")

        orient_spans = list(getattr(page, "text_spans", None) or [])
        orient_spans += list(getattr(page_lines, "text_spans", None) or [])
        stem_hint = _normalize_name_hint(args.pdf.stem)
        name_hints = []
        if stem_hint:
            name_hints.append(stem_hint)
            name_hints.extend(t for t in stem_hint.split() if len(t) >= 4)

        selected = select_faces_pyside6(
            faces_per_piece,
            lines,
            assembled=assembled_pat,
            text_spans=orient_spans,
            name_hints=name_hints,
        )

        fabrics = selected.get("fabrics", [])
        print(f"Fabrics: {len(fabrics)}")
        for fab in fabrics:
            print(
                f"  {fab['name']}: width={fab['width']} {fab['width_unit']}  "
                f"directional={fab['directional']}  pieces={len(fab['pieces'])}"
            )
            for i, p in enumerate(fab["pieces"]):
                print(
                    f"    [{i}] copies={p.get('copies', 1)}  "
                    f"area={p['area']:.0f}  peri={p['perimeter']:.0f}  "
                    f"lines={[ln['type'] for ln in p.get('lines') or []]}"
                )

        attach_lines_to_selection(selected, lines, tol=20.0)

        if not resolve_piece_lines(selected):
            print("Line selection cancelled – nothing written.")
            pattern_doc.close()
            instr_doc.close()
            return

        expand_folds_in_selection(selected)

        print("\n=== Text orientation (auto) ===", flush=True)
        orient_spans = list(getattr(page, "text_spans", None) or [])
        orient_spans += list(getattr(page_lines, "text_spans", None) or [])
        # Hints from file name, e.g. "rocky_mountain_a0_format_..." → "rocky mountain"
        stem_hint = _normalize_name_hint(args.pdf.stem)
        name_hints = []
        if stem_hint:
            name_hints.append(stem_hint)
            # also individual long tokens: "rocky", "mountain"
            name_hints.extend(t for t in stem_hint.split() if len(t) >= 4)
        print(
            f"  orient using {len(orient_spans)} text spans; "
            f"name_hints={name_hints!r}",
            flush=True,
        )
        attach_text_orientation(selected, orient_spans, name_hints=name_hints)

        print("\n=== Orientation review (directional) ===", flush=True)
        if not review_piece_orientations(
            selected, text_spans=orient_spans, name_hints=name_hints
        ):
            print("Orientation review cancelled – nothing written.")
            pattern_doc.close()
            instr_doc.close()
            return

        print("\n=== Final cut outlines (after folds) ===")
        preview_result = preview_final_pieces(
            selected, text_spans=orient_spans, name_hints=name_hints,
        )
        if preview_result is True:
            break
        if preview_result == "back":
            print("Going back to piece selection…")
            continue
        print("Preview cancelled – nothing written.")
        pattern_doc.close()
        instr_doc.close()
        return

    # Identity labels for placement PNG (name + number, pre-fold assignment)
    for fab in selected.get("fabrics") or []:
        pieces = fab.get("pieces") or []
        pools = assign_spans_to_pieces(pieces, orient_spans)
        for p, pool in zip(pieces, pools):
            id_spans = identity_spans_for_overlay(pool, name_hints=name_hints)
            labels = []
            for sp in id_spans:
                t = (sp.get("text") or "").strip()
                if not t:
                    continue
                origin = sp.get("origin") or [0.0, 0.0]
                d = sp.get("dir") or [1.0, 0.0]
                try:
                    size = float(sp.get("size") or 10.0)
                except Exception:
                    size = 10.0
                labels.append({
                    "text": t,
                    "origin": [float(origin[0]), float(origin[1])],
                    "size": size,
                    "dir": [float(d[0]), float(d[1])],
                })
            p["identity_labels"] = labels

    step_write_selected(selected, out_dir, stem)

    pattern_doc.close()
    instr_doc.close()
    print("\nDone outlining patterns. Continuing to pattern placement.")

    # Pattern placement phase    
    json_path = out_dir / f"{stem}_selected.json"

    place_from_json(
        data=json.loads(json_path.read_text(encoding="utf-8")),
        out_dir=out_dir,          # or out_dir / "placement"
        stem=stem,
        gap_cm=1.0,
        grid_cm=0.5,
    )    


if __name__ == "__main__":
    main()


# TODO

# Try showing text on outlines
# Direction of outline was wrong, need to infer orientation (Up/down) or ask user?
    # If a directional fabric was chosen, for that fabric alone, for each outline piece, the user must orient the piece in the correct orientation.
# Test window partly hidden by taskbar (Allegedly fixed)
# Some folded outlines a bit tiltted. Need to fix.
