"""
CraftLab element extraction: SAM2 masks -> clean, vector-ready elements (numpy / OpenCV).

Flow: letterbox the photo to a square for the Points Editor + SAM2, map the masks back to
the full-resolution photo, snap their edges to the photo, clean holes/islands, then turn
each element into a vector-ready bitmap (silhouette, ink lines or flat colours) and trace it.
"""
from __future__ import annotations

import math
import re

import cv2
import numpy as np

from . import craft_cv as cv
from . import depth as dp

PALETTE = [(0.90, 0.10, 0.29), (0.24, 0.71, 0.29), (0.26, 0.39, 0.85), (1.00, 0.67, 0.10), (0.57, 0.12, 0.71),
           (0.27, 0.80, 0.84), (0.94, 0.20, 0.90), (0.60, 0.80, 0.10), (0.98, 0.50, 0.45), (0.00, 0.50, 0.50),
           (0.67, 0.43, 0.16), (0.50, 0.00, 0.00)]


# ---------------------------------------------------------------------------- letterbox
def fit_square(img: np.ndarray, size: int = 1024):
    """Scale the long side to `size` and pad to a white square. Returns (square, pad_info)."""
    h, w = img.shape[:2]
    k = size / float(max(h, w))
    nw, nh = max(1, int(round(w * k))), max(1, int(round(h * k)))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    sq = np.ones((size, size, 3), np.float32)
    x0, y0 = (size - nw) // 2, (size - nh) // 2
    sq[y0:y0 + nh, x0:x0 + nw] = small[..., :3]
    return sq, {"size": size, "x0": x0, "y0": y0, "w": nw, "h": nh, "orig_w": w, "orig_h": h}


def unfit_mask(mask: np.ndarray, pad: dict | None, out_hw) -> np.ndarray:
    """Map a mask from letterboxed square space back to the original image size."""
    H, W = out_hw
    m = mask.astype(np.float32)
    if pad is not None and m.shape[0] == pad["size"] and m.shape[1] == pad["size"]:
        m = m[pad["y0"]:pad["y0"] + pad["h"], pad["x0"]:pad["x0"] + pad["w"]]
    if m.shape[:2] != (H, W):
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
    return np.clip(m, 0, 1)


# ---------------------------------------------------------------------------- mask cleanup
def _remove_small(binary: np.ndarray, min_px: int) -> np.ndarray:
    if min_px <= 0:
        return binary
    n, lab, st, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_px
    return keep[lab]


def _fill_holes(binary: np.ndarray, max_hole_px: int) -> np.ndarray:
    """Fill enclosed holes up to max_hole_px (-1 = all). Big intentional holes (a ring's centre) stay."""
    if max_hole_px == 0:
        return binary
    inv = (~binary).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])).tolist())
    fill = np.zeros(n, bool)
    for i in range(1, n):
        if i in border:
            continue
        if max_hole_px < 0 or st[i, cv2.CC_STAT_AREA] <= max_hole_px:
            fill[i] = True
    return binary | fill[lab]


def refine_mask(mask: np.ndarray, guide: np.ndarray | None, edge_radius: int = 6, edge_eps: float = 1e-3,
                threshold: float = 0.5, max_hole_px: int = 400, min_island_px: int = 200, smooth_px: float = 1.5,
                grow_px: int = 0) -> np.ndarray:
    """SAM2 mask -> clean binary mask aligned with the photo's edges."""
    m = mask.astype(np.float32)
    if guide is not None and edge_radius > 0:
        # guided filter with the photo turns SAM's blocky upsampled edge into one that follows the image
        m = dp.guided_filter(cv.gray_of(guide), m, int(edge_radius), float(edge_eps))
    if smooth_px > 0:
        m = cv2.GaussianBlur(m, (0, 0), smooth_px)
    b = m >= threshold
    b = _remove_small(b, min_island_px)
    b = _fill_holes(b, max_hole_px)
    b = _remove_small(b, min_island_px)
    if grow_px:
        k = abs(int(grow_px)) * 2 + 1
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        b = (cv2.dilate if grow_px > 0 else cv2.erode)(b.astype(np.uint8), se) > 0
    return b.astype(np.float32)


def overlay(img: np.ndarray, masks: list, alpha: float = 0.45) -> np.ndarray:
    """Numbered, colour-coded preview of the selected elements."""
    out = cv.to_u8(img[..., :3]).copy()
    base = out.astype(np.float32)
    H, W = out.shape[:2]
    for i, m in enumerate(masks):
        col = np.array(PALETTE[i % len(PALETTE)]) * 255
        sel = m >= 0.5
        base[sel] = base[sel] * (1 - alpha) + col * alpha
    out = np.clip(base, 0, 255).astype(np.uint8)
    th = max(2, int(max(H, W) / 500))
    fs = max(0.6, max(H, W) / 900)
    for i, m in enumerate(masks):
        col = tuple(int(c * 255) for c in PALETTE[i % len(PALETTE)])
        b = (m >= 0.5).astype(np.uint8)
        cnts, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cnts, -1, col, th, cv2.LINE_AA)
        if b.any():
            dt = cv2.distanceTransform(b, cv2.DIST_L2, 3)
            y, x = np.unravel_index(dt.argmax(), dt.shape)
            txt = str(i + 1)
            (tw, tht), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, th + 1)
            cv2.putText(out, txt, (int(x - tw / 2), int(y + tht / 2)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255),
                        th + 3, cv2.LINE_AA)
            cv2.putText(out, txt, (int(x - tw / 2), int(y + tht / 2)), cv2.FONT_HERSHEY_SIMPLEX, fs, col, th + 1,
                        cv2.LINE_AA)
    return cv.to_f32(out)


# ---------------------------------------------------------------------------- vector prep
def prep_element(img: np.ndarray, mask: np.ndarray, mode: str = "ink_lines", pad_px: int = 16,
                 supersample: int = 2, ink_method: str = "otsu", threshold: float = 0.5, n_colors: int = 4,
                 despeckle_px: int = 30, close_gaps_px: int = 1, seed: int = 0) -> dict | None:
    """Crop one element and binarise / posterise it for tracing. Coordinates in original pixels."""
    sel = mask >= 0.5
    if not sel.any():
        return None
    ys, xs = np.nonzero(sel)
    H, W = mask.shape
    x0, x1 = max(0, xs.min() - pad_px), min(W, xs.max() + 1 + pad_px)
    y0, y1 = max(0, ys.min() - pad_px), min(H, ys.max() + 1 + pad_px)
    crop = img[y0:y1, x0:x1, :3]
    cm = mask[y0:y1, x0:x1].astype(np.float32)
    s = max(1, int(supersample))
    if s > 1:  # upsampling before binarising gives smoother traced curves
        crop = np.clip(cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC), 0, 1)
        cm = cv2.resize(cv2.GaussianBlur(cm, (0, 0), 0.7), None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
    msk = cm >= 0.5
    dsp = int(despeckle_px * s * s)
    out = {"x0": int(x0), "y0": int(y0), "scale": s, "mode": mode, "mask": msk.astype(np.float32)}
    if mode == "silhouette":
        ink = msk
        out["ink"] = ink.astype(np.float32)
        out["preview"] = cv.gray_to_rgb(1.0 - ink.astype(np.float32))
    elif mode == "ink_lines":
        g = cv.gray_of(crop)
        g = dp.robust_normalize(g, msk.astype(np.float32), 0.5, 99.5)
        if ink_method == "otsu":
            vals = cv.to_u8(g[msk]).reshape(-1, 1)
            t, _ = cv2.threshold(vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            ink = (g * 255 < t) & msk
        elif ink_method == "adaptive":
            blk = max(3, (int(min(g.shape) / 12) | 1))
            th = cv2.adaptiveThreshold(cv.to_u8(g), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, blk, 6)
            ink = (th == 0) & msk
        else:
            ink = (g < threshold) & msk
        if close_gaps_px > 0:
            k = close_gaps_px * s * 2 + 1
            ink = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_CLOSE,
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
            ink &= msk
        ink = _remove_small(ink, dsp)
        # remove tiny white specks inside ink too
        ink = ~_remove_small(~ink, dsp // 2) & msk if dsp > 1 else ink
        out["ink"] = ink.astype(np.float32)
        out["preview"] = cv.gray_to_rgb(1.0 - ink.astype(np.float32))
    elif mode == "posterize":
        poster, masks, pal = cv.color_layers(crop, max(2, int(n_colors)), msk.astype(np.float32),
                                             min_area_px=max(1, dsp), smooth=2, seed=seed)
        out["layers"] = masks
        out["palette"] = pal
        out["preview"] = np.where(msk[..., None], poster, 1.0).astype(np.float32)
    else:
        raise ValueError(mode)
    return out


def pad_batch(arrs: list, fill=1.0) -> list:
    """Pad images to a common size so they can travel as one ComfyUI batch."""
    if not arrs:
        return arrs
    H = max(a.shape[0] for a in arrs)
    W = max(a.shape[1] for a in arrs)
    out = []
    for a in arrs:
        shp = (H, W) + a.shape[2:]
        c = np.full(shp, fill, np.float32)
        c[:a.shape[0], :a.shape[1]] = a
        out.append(c)
    return out


def contact_sheet(previews: list, cell: int = 320) -> np.ndarray:
    n = len(previews)
    if n == 0:
        return np.ones((cell, cell, 3), np.float32)
    cols = min(4, n)
    rows = int(math.ceil(n / cols))
    sheet = np.ones((rows * cell, cols * cell, 3), np.float32) * 0.93
    for i, p in enumerate(previews):
        h, w = p.shape[:2]
        k = (cell - 24) / max(h, w)
        sm = cv2.resize(p, (max(1, int(w * k)), max(1, int(h * k))), interpolation=cv2.INTER_AREA)
        r, c = divmod(i, cols)
        y = r * cell + (cell - sm.shape[0]) // 2
        x = c * cell + (cell - sm.shape[1]) // 2
        sheet[y:y + sm.shape[0], x:x + sm.shape[1]] = sm
        col = PALETTE[i % len(PALETTE)]
        u8 = cv.to_u8(sheet)
        cv2.putText(u8, str(i + 1), (c * cell + 8, r * cell + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    tuple(int(v * 255) for v in col), 2, cv2.LINE_AA)
        sheet = cv.to_f32(u8)
    return sheet


# ---------------------------------------------------------------------------- tracing
_INNER = re.compile(r"<svg\b[^>]*>(.*)</svg>", re.S)


def _inner_svg(svg: str) -> str:
    """Body of an SVG (drops <metadata>), for embedding inside a <g transform>."""
    m = _INNER.search(svg)
    body = m.group(1) if m else ""
    return re.sub(r"<metadata>.*?</metadata>", "", body, flags=re.S).strip()


def _trace_px(binary: np.ndarray, engine: str, speckle: int, smoothness: float, fill: str) -> str:
    """Trace in pixel units and return SVG body markup (no wrapper)."""
    h, w = binary.shape
    eng = engine
    if eng == "auto":
        eng = "potrace" if cv.potrace_available() else ("vtracer" if cv.vtracer is not None else "opencv")
    if eng == "potrace":
        import os
        import subprocess
        import tempfile
        from PIL import Image
        with tempfile.TemporaryDirectory() as td:
            pbm, out = os.path.join(td, "e.pbm"), os.path.join(td, "e.svg")
            Image.fromarray(((1 - binary) * 255).astype(np.uint8)).convert("1").save(pbm)
            # no -W: potrace then works in pixel units (1 px = 1 pt)
            subprocess.run([cv.potrace_path(), pbm, "-s", "-o", out, "-t", str(int(speckle)), "-a",
                            str(smoothness), "-C", fill], check=True, capture_output=True)
            with open(out, encoding="utf-8") as f:
                return _inner_svg(f.read())
    if eng == "vtracer":
        import io
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(((1 - binary) * 255).astype(np.uint8)).convert("RGB").save(buf, "PNG")
        svg = cv.vtracer.convert_raw_image_to_svg(buf.getvalue(), img_format="png", colormode="binary",
                                                  filter_speckle=int(speckle), mode="spline")
        return _inner_svg(svg).replace('fill="#000000"', f'fill="{fill}"')
    if eng == "shapes":
        from . import shapes as sh
        items = sh.trace(binary.astype(np.uint8), tol=2.0, min_area=max(8, speckle), opts={})
        return sh.items_to_svg_body(items, fill)
    d = cv._contours_to_path(binary.astype(np.uint8), 0.8, smooth=True)
    return f'<path d="{d}" fill="{fill}" fill-rule="evenodd"/>' if d else ""


def element_svg_body(el: dict, engine="auto", speckle=4, smoothness=1.0, color_ink="#000000") -> str:
    """Traced markup for one element in its own (supersampled crop) pixel space."""
    if el["mode"] == "posterize":
        parts = []
        for k, (m, col) in enumerate(zip(el["layers"], el["palette"])):
            hx = "#%02x%02x%02x" % tuple((np.clip(col, 0, 1) * 255).round().astype(int))
            body = _trace_px((m >= 0.5).astype(np.uint8), engine, speckle, smoothness, hx)
            parts.append(f'<g id="colour_{k + 1}_{hx[1:]}">{body}</g>')
        return "\n".join(parts)
    return _trace_px((el["ink"] >= 0.5).astype(np.uint8), engine, speckle, smoothness, color_ink)


def combined_svg(elements: list, bodies: list, img_w: int, img_h: int, width_mm: float) -> str:
    groups = []
    for i, (el, body) in enumerate(zip(elements, bodies)):
        s = el["scale"]
        groups.append(f'<g id="element_{i + 1}" transform="translate({el["x0"]},{el["y0"]}) scale({1.0 / s:.6f})">'
                      f'\n{body}\n</g>')
    return cv._svg_wrap("\n".join(groups), img_w, img_h, width_mm)


def single_svg(el: dict, body: str, img_w: int, width_mm: float) -> str:
    h, w = el["mask"].shape
    mm_per_px = width_mm / img_w / el["scale"]
    return cv._svg_wrap(body, w, h, w * mm_per_px)
