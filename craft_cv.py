"""
CraftLab conventional computer-vision core.

Everything here is plain numpy / OpenCV / PIL so it can run (and be tested)
without ComfyUI or torch. Conventions:
  * image: float32 numpy array, H x W x 3, values 0..1
  * mask:  float32 numpy array, H x W, values 0..1 (1 = subject / keep)
"""
from __future__ import annotations

import io
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile

import cv2
import numpy as np
from PIL import Image

try:  # optional speed-up for error-diffusion dithers
    from numba import njit  # type: ignore
except Exception:  # pragma: no cover
    njit = None

try:  # optional colour/binary tracer (pip install vtracer)
    import vtracer  # type: ignore
except Exception:  # pragma: no cover
    vtracer = None


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def to_u8(img: np.ndarray) -> np.ndarray:
    return (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def to_f32(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float32) / 255.0


def gray_of(img: np.ndarray) -> np.ndarray:
    """Perceptual luminance (Rec.709)."""
    if img.ndim == 2:
        return img.astype(np.float32)
    return (0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]).astype(np.float32)


def gray_to_rgb(g: np.ndarray) -> np.ndarray:
    return np.repeat(g[..., None], 3, axis=2).astype(np.float32)


def composite_on_white(img: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    if mask is None:
        return img
    m = mask[..., None]
    return img * m + (1.0 - m)


def resize_to_megapixels(img: np.ndarray, megapixels: float, multiple: int = 32) -> np.ndarray:
    h, w = img.shape[:2]
    scale = math.sqrt(megapixels * 1_000_000 / float(h * w))
    nw = max(multiple, int(round(w * scale / multiple)) * multiple)
    nh = max(multiple, int(round(h * scale / multiple)) * multiple)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LANCZOS4
    return cv2.resize(img, (nw, nh), interpolation=interp)


def size_for_aspect(aspect: str, megapixels: float, multiple: int = 32) -> tuple[int, int]:
    """'4:3' -> (width, height) at the requested area, edges multiple of `multiple`."""
    try:
        a, b = [float(x) for x in re.split(r"[:x/]", aspect.strip())[:2]]
        ratio = max(1 / 3, min(3.0, a / b))  # H3-Image supports 1:3 .. 3:1
    except Exception:
        ratio = 1.0
    area = megapixels * 1_000_000
    w = math.sqrt(area * ratio)
    h = w / ratio
    w = max(multiple, int(round(w / multiple)) * multiple)
    h = max(multiple, int(round(h / multiple)) * multiple)
    return w, h


# --------------------------------------------------------------------------
# background removal (conventional fallback; ML path lives in ml_models.py)
# --------------------------------------------------------------------------
def floodfill_background_mask(img: np.ndarray, tolerance: float = 0.08, feather_px: int = 2) -> np.ndarray:
    """Remove a (near) plain background by flood-filling from the borders.

    Works very well on generated art because the agent asks for a pure white
    background. Returns mask with 1 = subject.
    """
    u8 = to_u8(img)
    h, w = u8.shape[:2]
    # estimate background colour from the border pixels
    border = np.concatenate([u8[0], u8[-1], u8[:, 0], u8[:, -1]], axis=0).astype(np.float32)
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(u8.astype(np.float32) - bg[None, None, :], axis=2) / (255.0 * math.sqrt(3))
    candidate = (dist <= tolerance).astype(np.uint8)
    # keep only background-coloured regions connected to the border
    _, labels = cv2.connectedComponents(candidate, connectivity=4)
    border_labels = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    border_cand = np.concatenate([candidate[0], candidate[-1], candidate[:, 0], candidate[:, -1]])
    edge_labels = np.unique(border_labels[border_cand == 1])
    bgmask = np.isin(labels, edge_labels) & (candidate == 1)
    subject = (~bgmask).astype(np.float32)
    if feather_px > 0:
        k = feather_px * 2 + 1
        subject = cv2.GaussianBlur(subject, (k, k), 0)
    return subject


def refine_mask(mask: np.ndarray, threshold: float = 0.5, fill_holes: bool = True,
                min_area_px: int = 64, feather_px: int = 1) -> np.ndarray:
    m = (mask >= threshold).astype(np.uint8)
    if min_area_px > 0:
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        keep = np.zeros(n, dtype=bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area_px
        m = keep[lab].astype(np.uint8)
    if fill_holes:
        m = fill_mask_holes(m)
    out = m.astype(np.float32)
    if feather_px > 0:
        k = feather_px * 2 + 1
        out = cv2.GaussianBlur(out, (k, k), 0)
    return out


def fill_mask_holes(m: np.ndarray) -> np.ndarray:
    m = (m > 0).astype(np.uint8)
    h, w = m.shape
    ff = np.zeros((h + 2, w + 2), np.uint8)
    inv = m.copy()
    cv2.floodFill(inv, ff, (0, 0), 1)
    holes = (inv == 0).astype(np.uint8)
    return np.maximum(m, holes)


# --------------------------------------------------------------------------
# laser engraving prep
# --------------------------------------------------------------------------
def adjust_tone(g: np.ndarray, brightness: float = 0.0, contrast: float = 1.0, gamma: float = 1.0,
                clahe: float = 0.0, sharpen: float = 0.0) -> np.ndarray:
    """Tone-adjust a grayscale 0..1 image."""
    out = g.astype(np.float32)
    if clahe > 0:
        c = cv2.createCLAHE(clipLimit=float(clahe), tileGridSize=(8, 8))
        out = to_f32(c.apply(to_u8(out)))
    out = (out - 0.5) * contrast + 0.5 + brightness
    out = np.clip(out, 0, 1)
    if gamma != 1.0:
        out = np.power(out, 1.0 / max(gamma, 1e-3))
    if sharpen > 0:
        blur = cv2.GaussianBlur(out, (0, 0), 1.2)
        out = np.clip(out + sharpen * (out - blur), 0, 1)
    return out.astype(np.float32)


_KERNELS = {
    # (dy, dx, weight) relative to the current pixel; divisor applied below
    "floyd_steinberg": ([(0, 1, 7), (1, -1, 3), (1, 0, 5), (1, 1, 1)], 16),
    "atkinson": ([(0, 1, 1), (0, 2, 1), (1, -1, 1), (1, 0, 1), (1, 1, 1), (2, 0, 1)], 8),
    "jarvis": ([(0, 1, 7), (0, 2, 5), (1, -2, 3), (1, -1, 5), (1, 0, 7), (1, 1, 5), (1, 2, 3),
                (2, -2, 1), (2, -1, 3), (2, 0, 5), (2, 1, 3), (2, 2, 1)], 48),
    "stucki": ([(0, 1, 8), (0, 2, 4), (1, -2, 2), (1, -1, 4), (1, 0, 8), (1, 1, 4), (1, 2, 2),
                (2, -2, 1), (2, -1, 2), (2, 0, 4), (2, 1, 2), (2, 2, 1)], 42),
}


def _diffuse_py(g: np.ndarray, dy: np.ndarray, dx: np.ndarray, wt: np.ndarray) -> np.ndarray:
    h, w = g.shape
    buf = g.astype(np.float64).copy()
    out = np.zeros((h, w), np.uint8)
    rows = [list(r) for r in buf]
    taps = list(zip(dy.tolist(), dx.tolist(), wt.tolist()))
    for y in range(h):
        row = rows[y]
        orow = out[y]
        for x in range(w):
            old = row[x]
            new = 1.0 if old >= 0.5 else 0.0
            if new:
                orow[x] = 1
            err = old - new
            if err == 0.0:
                continue
            for ddy, ddx, ww in taps:
                yy = y + ddy
                xx = x + ddx
                if 0 <= xx < w and yy < h:
                    rows[yy][xx] += err * ww
    return out


if njit is not None:  # pragma: no cover - only on machines with numba
    @njit(cache=True)
    def _diffuse_nb(g, dy, dx, wt):
        h, w = g.shape
        buf = g.astype(np.float64).copy()
        out = np.zeros((h, w), np.uint8)
        for y in range(h):
            for x in range(w):
                old = buf[y, x]
                new = 1.0 if old >= 0.5 else 0.0
                if new == 1.0:
                    out[y, x] = 1
                err = old - new
                for k in range(dy.shape[0]):
                    yy = y + dy[k]
                    xx = x + dx[k]
                    if 0 <= xx < w and yy < h:
                        buf[yy, xx] += err * wt[k]
        return out


def error_diffusion(g: np.ndarray, method: str) -> np.ndarray:
    """Return binary 0/1 float image (1 = white / no burn)."""
    if method == "floyd_steinberg":
        # PIL's C implementation is fast
        im = Image.fromarray(to_u8(g), mode="L").convert("1", dither=Image.Dither.FLOYDSTEINBERG)
        return (np.asarray(im, dtype=np.uint8) > 0).astype(np.float32)
    taps, div = _KERNELS[method]
    dy = np.array([t[0] for t in taps], np.int64)
    dx = np.array([t[1] for t in taps], np.int64)
    wt = np.array([t[2] / div for t in taps], np.float64)
    fn = _diffuse_nb if njit is not None else _diffuse_py
    return fn(g, dy, dx, wt).astype(np.float32)


def bayer_matrix(n: int) -> np.ndarray:
    m = np.array([[0, 2], [3, 1]], dtype=np.float32)
    while m.shape[0] < n:
        k = m.shape[0]
        m = np.block([[4 * m, 4 * m + 2], [4 * m + 3, 4 * m + 1]])
    return (m + 0.5) / (m.size)


def ordered_dither(g: np.ndarray, size: int = 8) -> np.ndarray:
    t = bayer_matrix(size)
    h, w = g.shape
    tiled = np.tile(t, (h // size + 1, w // size + 1))[:h, :w]
    return (g > tiled).astype(np.float32)


def halftone(g: np.ndarray, cell: int = 8, angle_deg: float = 45.0) -> np.ndarray:
    """Classic AM halftone dots (good for slate / tiles)."""
    h, w = g.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a = math.radians(angle_deg)
    u = (xx * math.cos(a) + yy * math.sin(a)) / cell
    v = (-xx * math.sin(a) + yy * math.cos(a)) / cell
    fu = u - np.floor(u) - 0.5
    fv = v - np.floor(v) - 0.5
    d = np.sqrt(fu ** 2 + fv ** 2) / 0.7071  # 0 at centre .. 1 at corner
    darkness = 1.0 - g
    return (d > np.sqrt(np.clip(darkness, 0, 1))).astype(np.float32)


def laser_prep(img: np.ndarray, mode: str = "jarvis", mask: np.ndarray | None = None,
               brightness: float = 0.0, contrast: float = 1.15, gamma: float = 1.0,
               clahe: float = 1.5, sharpen: float = 0.5, threshold: float = 0.5,
               invert: bool = False, dot_size: int = 6) -> np.ndarray:
    """Turn artwork into an engraving-ready image. Black = burn.

    Returns H x W float32 grayscale.
    """
    img = composite_on_white(img, mask)
    g = adjust_tone(gray_of(img), brightness, contrast, gamma, clahe, sharpen)
    if invert:  # e.g. slate, black anodised aluminium: the laser makes it lighter
        g = 1.0 - g
    if mode == "grayscale":
        out = g
    elif mode == "threshold":
        out = (g >= threshold).astype(np.float32)
    elif mode == "otsu":
        _, th = cv2.threshold(to_u8(g), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        out = to_f32(th)
    elif mode == "adaptive":
        th = cv2.adaptiveThreshold(to_u8(g), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
                                   max(3, (min(g.shape) // 40) | 1), 4)
        out = to_f32(th)
    elif mode == "ordered":
        out = ordered_dither(g, 8)
    elif mode == "halftone":
        out = halftone(g, max(3, int(dot_size)))
    elif mode in _KERNELS:
        out = error_diffusion(g, mode)
    else:
        raise ValueError(f"unknown mode {mode}")
    if mask is not None:
        # background is never burned, even when the subject is inverted
        out = np.where(mask >= 0.5, out, 1.0)
    return out.astype(np.float32)


# --------------------------------------------------------------------------
# colour layer separation
# --------------------------------------------------------------------------
def color_layers(img: np.ndarray, n_colors: int = 6, mask: np.ndarray | None = None,
                 min_area_px: int = 50, smooth: int = 2, seed: int = 0):
    """k-means in CIELAB. Returns (posterized_img, masks[N,H,W], palette_rgb[N,3])."""
    h, w = img.shape[:2]
    lab = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2LAB)
    if smooth > 0:
        lab = cv2.bilateralFilter(lab, d=smooth * 2 + 1, sigmaColor=12, sigmaSpace=smooth * 2 + 1)
    sel = np.ones((h, w), bool) if mask is None else (mask >= 0.5)
    px = lab[sel].reshape(-1, 3)
    if px.shape[0] == 0:
        return img, np.zeros((0, h, w), np.float32), np.zeros((0, 3), np.float32)
    rng = np.random.default_rng(seed)
    sample = px if px.shape[0] <= 200_000 else px[rng.choice(px.shape[0], 200_000, replace=False)]
    k = int(max(1, min(n_colors, sample.shape[0])))
    cv2.setRNGSeed(seed)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, _, centers = cv2.kmeans(sample.astype(np.float32), k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    # assign every pixel to nearest centre
    d = ((lab.reshape(-1, 1, 3) - centers[None]) ** 2).sum(-1)
    labels = d.argmin(1).reshape(h, w)
    if min_area_px > 0:
        labels = _absorb_small_regions(labels, sel, min_area_px)
    labels = np.where(sel, labels, -1)
    # order layers light -> dark (useful for stacked / layered cuts)
    order = np.argsort(-centers[:, 0])
    masks, pal = [], []
    poster = np.ones_like(img)
    for idx in order:
        m = (labels == idx)
        if not m.any():
            continue
        rgb = cv2.cvtColor(centers[idx][None, None, :].astype(np.float32), cv2.COLOR_LAB2RGB)[0, 0]
        rgb = np.clip(rgb, 0, 1)
        poster[m] = rgb
        masks.append(m.astype(np.float32))
        pal.append(rgb)
    return poster.astype(np.float32), np.stack(masks).astype(np.float32), np.array(pal, np.float32)


def _absorb_small_regions(labels: np.ndarray, sel: np.ndarray, min_area: int) -> np.ndarray:
    """Merge specks smaller than min_area into the surrounding majority label."""
    out = labels.copy()
    for lab_id in np.unique(labels):
        m = ((labels == lab_id) & sel).astype(np.uint8)
        n, cc, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        small = np.where(stats[1:, cv2.CC_STAT_AREA] < min_area)[0] + 1
        if small.size == 0:
            continue
        smask = np.isin(cc, small)
        out[smask] = -1
    # fill -1 holes with nearest valid label via mode filter iterations
    hole = (out == -1) & sel
    if hole.any():
        valid = (~hole) & sel
        # distance-transform based nearest-label fill
        inv = (~valid).astype(np.uint8)
        _, idx = cv2.distanceTransformWithLabels(inv, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
        ys, xs = np.nonzero(valid)
        lut = np.zeros(idx.max() + 1, np.int64)
        lut[idx[ys, xs]] = out[ys, xs]
        out[hole] = lut[idx[hole]]
    return out


# --------------------------------------------------------------------------
# vectorisation
# --------------------------------------------------------------------------
def px_per_mm(width_px: int, width_mm: float) -> float:
    return width_px / max(width_mm, 1e-6)


def kerf_offset(binary: np.ndarray, kerf_mm: float, ppmm: float) -> np.ndarray:
    """Grow solid (1) regions by half the kerf so cut parts keep their size."""
    r = kerf_mm * 0.5 * ppmm
    if r < 0.5:
        return binary
    k = int(round(r)) * 2 + 1
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.dilate(binary.astype(np.uint8), se).astype(binary.dtype)


def _svg_wrap(body: str, w_px: int, h_px: int, width_mm: float) -> str:
    height_mm = width_mm * h_px / w_px
    return (f'<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_mm:.3f}mm" height="{height_mm:.3f}mm" '
            f'viewBox="0 0 {w_px} {h_px}">\n{body}\n</svg>\n')


def _set_svg_physical_size(svg: str, w_px: int, h_px: int, width_mm: float) -> str:
    """Rewrite the root <svg> width/height to millimetres, keeping a pixel viewBox."""
    height_mm = width_mm * h_px / w_px
    m = re.search(r"<svg\b[^>]*>", svg)
    if not m:
        return svg
    tag = m.group(0)
    new = re.sub(r'\swidth="[^"]*"', "", tag)
    new = re.sub(r'\sheight="[^"]*"', "", new)
    if "viewBox" not in new:
        new = new[:-1] + f' viewBox="0 0 {w_px} {h_px}">'
    new = new[:-1] + f' width="{width_mm:.3f}mm" height="{height_mm:.3f}mm">'
    return svg.replace(tag, new, 1)


def _contours_to_path(binary: np.ndarray, epsilon_px: float, smooth: bool) -> str:
    """Closed contours of `binary` (1 = filled) as an SVG path 'd' (evenodd)."""
    cnts, _ = cv2.findContours(binary.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    parts = []
    for c in cnts:
        if len(c) < 3:
            continue
        if smooth and len(c) > 8:
            pts = c[:, 0, :].astype(np.float32)
            # circular moving average to remove pixel staircase before simplifying
            k = 3
            pad = np.concatenate([pts[-k:], pts, pts[:k]])
            ker = np.ones(2 * k + 1) / (2 * k + 1)
            sx = np.convolve(pad[:, 0], ker, "valid")
            sy = np.convolve(pad[:, 1], ker, "valid")
            c = np.stack([sx, sy], 1)[:, None, :].astype(np.float32)
        a = cv2.approxPolyDP(c, epsilon_px, True)
        if len(a) < 3:
            continue
        p = a[:, 0, :]
        parts.append("M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in p) + " Z")
    return " ".join(parts)


def potrace_path() -> str | None:
    """Find potrace: $CRAFTLAB_POTRACE, then CraftLab/bin/ (drop potrace.exe there on Windows), then PATH."""
    env = os.environ.get("CRAFTLAB_POTRACE")
    if env and os.path.isfile(env):
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    for name in ("potrace.exe", "potrace"):
        p = os.path.join(here, "bin", name)
        if os.path.isfile(p):
            return p
    return shutil.which("potrace")


def potrace_available() -> bool:
    return potrace_path() is not None


def trace_binary(binary: np.ndarray, width_mm: float, engine: str = "auto", turdsize: int = 4,
                 alphamax: float = 1.0, opttolerance: float = 0.2, epsilon_px: float = 1.0,
                 fill: str = "#000000") -> str:
    """Trace a 0/1 image (1 = solid/ink) to SVG with physical size."""
    h, w = binary.shape
    eng = engine
    if eng == "auto":
        eng = "potrace" if potrace_available() else ("vtracer" if vtracer is not None else "opencv")
    if eng == "potrace":
        if not potrace_available():
            raise RuntimeError("potrace not found: put potrace.exe in ComfyUI-CraftLab/bin (Windows) or install it (apt/brew install potrace), or choose another engine")
        with tempfile.TemporaryDirectory() as td:
            pbm = os.path.join(td, "in.pbm")
            out = os.path.join(td, "out.svg")
            # potrace traces BLACK pixels; PIL mode '1' stores 0 = black
            Image.fromarray(((1 - binary) * 255).astype(np.uint8)).convert("1").save(pbm)
            cmd = [potrace_path(), pbm, "-s", "-o", out, "-t", str(int(turdsize)), "-a", str(alphamax),
                   "-O", str(opttolerance), "-C", fill, "-W", f"{width_mm}mm"]
            subprocess.run(cmd, check=True, capture_output=True)
            with open(out, "r", encoding="utf-8") as f:
                return f.read()
    if eng == "vtracer":
        if vtracer is None:
            raise RuntimeError("vtracer not installed (pip install vtracer) - choose another engine")
        buf = io.BytesIO()
        Image.fromarray(((1 - binary) * 255).astype(np.uint8)).convert("RGB").save(buf, "PNG")
        svg = vtracer.convert_raw_image_to_svg(buf.getvalue(), img_format="png", colormode="binary",
                                               filter_speckle=int(turdsize), mode="spline")
        return _set_svg_physical_size(svg, w, h, width_mm)
    if eng == "shapes":  # Illustrator-style: real circles / rects / polygons + smooth Beziers
        from . import shapes as sh
        items = sh.trace(binary.astype(np.uint8), tol=1.5, min_area=max(8, turdsize), opts={})
        return _svg_wrap(sh.items_to_svg_body(items, fill), w, h, width_mm)
    # opencv fallback (always available)
    d = _contours_to_path(binary, epsilon_px, smooth=True)
    body = f'<path d="{d}" fill="{fill}" fill-rule="evenodd" stroke="none"/>'
    return _svg_wrap(body, w, h, width_mm)


def trace_color_layers(masks: np.ndarray, palette: np.ndarray, width_mm: float,
                       epsilon_px: float = 1.0) -> str:
    """One <g> per colour layer - imports into xTool Studio / LightBurn as separate layers."""
    n, h, w = masks.shape
    groups = []
    for i in range(n):
        d = _contours_to_path((masks[i] >= 0.5).astype(np.uint8), epsilon_px, smooth=True)
        if not d:
            continue
        r, g, b = (np.clip(palette[i], 0, 1) * 255).astype(int)
        hexc = f"#{r:02x}{g:02x}{b:02x}"
        groups.append(f'<g id="layer_{i + 1}_{hexc[1:]}"><path d="{d}" fill="{hexc}" fill-rule="evenodd"/></g>')
    return _svg_wrap("\n".join(groups), w, h, width_mm)


# --------------------------------------------------------------------------
# print-then-cut / sticker contour
# --------------------------------------------------------------------------
def offset_outline(mask: np.ndarray, offset_px: float, smooth_px: float = 4.0,
                   outer_only: bool = True) -> np.ndarray:
    """Expand subject mask by offset_px and round it off for a die-cut line."""
    m = (mask >= 0.5).astype(np.uint8)
    m = fill_mask_holes(m) if outer_only else m
    # Euclidean offset using the distance transform (exact, round corners)
    dist = cv2.distanceTransform((1 - m).astype(np.uint8), cv2.DIST_L2, 5)
    grown = (dist <= offset_px).astype(np.float32)
    if smooth_px > 0:
        grown = cv2.GaussianBlur(grown, (0, 0), smooth_px)
        grown = (grown >= 0.5).astype(np.float32)
    if outer_only:
        # merge everything into the outer silhouette(s) and drop tiny islands
        grown = fill_mask_holes(grown.astype(np.uint8)).astype(np.float32)
    return grown


def cutline_svg(outline: np.ndarray, width_mm: float, stroke: str = "#ff0000",
                epsilon_px: float = 0.8) -> str:
    h, w = outline.shape
    d = _contours_to_path((outline >= 0.5).astype(np.uint8), epsilon_px, smooth=True)
    stroke_w = max(1.0, w / max(width_mm, 1) * 0.1)  # ~0.1 mm hairline
    body = f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{stroke_w:.2f}"/>'
    return _svg_wrap(body, w, h, width_mm)


def draw_outline_preview(img: np.ndarray, outline: np.ndarray, color=(1.0, 0.0, 0.0), thickness: int = 3) -> np.ndarray:
    u8 = to_u8(img).copy()
    cnts, _ = cv2.findContours((outline >= 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(u8, cnts, -1, tuple(int(c * 255) for c in color), thickness, lineType=cv2.LINE_AA)
    return to_f32(u8)


# --------------------------------------------------------------------------
# relief / height-map
# --------------------------------------------------------------------------
def relief_prep(depth: np.ndarray, mask: np.ndarray | None = None, low_pct: float = 2.0,
                high_pct: float = 98.0, gamma: float = 1.0, blur_px: float = 1.5,
                levels: int = 0, background: float = 0.0, detail: float = 0.0,
                detail_src: np.ndarray | None = None) -> np.ndarray:
    """Normalise a depth map into a relief height-map (white = high / closest)."""
    d = depth.astype(np.float32)
    sel = np.ones_like(d, bool) if mask is None else (mask >= 0.5)
    vals = d[sel] if sel.any() else d.ravel()
    lo, hi = np.percentile(vals, [low_pct, high_pct])
    d = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
    if gamma != 1.0:
        d = np.power(d, 1.0 / max(gamma, 1e-3))
    if detail > 0 and detail_src is not None:
        # add high-frequency texture from the artwork luminance (fine carving detail)
        g = gray_of(detail_src)
        hp = g - cv2.GaussianBlur(g, (0, 0), 3)
        d = np.clip(d + detail * hp, 0, 1)
    if blur_px > 0:
        d = cv2.GaussianBlur(d, (0, 0), blur_px)
    if levels and levels > 1:
        d = np.round(d * (levels - 1)) / (levels - 1)
    if mask is not None:
        d = d * mask + background * (1 - mask)
    return d.astype(np.float32)


def heightmap_to_stl(height: np.ndarray, path: str, width_mm: float = 100.0, max_height_mm: float = 5.0,
                     base_mm: float = 2.0, grid: int = 256, mask: np.ndarray | None = None) -> int:
    """Write a closed (watertight) binary STL of a height-field slab. Returns triangle count."""
    h, w = height.shape
    scale = grid / max(h, w)
    gw, gh = max(2, int(round(w * scale))), max(2, int(round(h * scale)))
    z = cv2.resize(height.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
    sx = width_mm / (gw - 1)
    depth_mm = sx * (gh - 1)
    top = base_mm + z * max_height_mm
    xs = np.arange(gw) * sx
    ys = (gh - 1 - np.arange(gh)) * sx  # flip so the image is upright when viewed from +Z
    tris = []

    def quad(a, b, c, d):  # counter-clockwise when viewed from outside
        tris.append((a, b, c))
        tris.append((a, c, d))

    P = lambda i, j, zz: (xs[j], ys[i], zz)
    for i in range(gh - 1):
        for j in range(gw - 1):
            # top surface (normal +Z)
            quad(P(i + 1, j, top[i + 1, j]), P(i + 1, j + 1, top[i + 1, j + 1]),
                 P(i, j + 1, top[i, j + 1]), P(i, j, top[i, j]))
            # bottom (normal -Z)
            quad(P(i, j, 0.0), P(i, j + 1, 0.0), P(i + 1, j + 1, 0.0), P(i + 1, j, 0.0))
    # side walls
    for j in range(gw - 1):
        i = 0  # top edge of image (max y)
        quad(P(i, j, 0.0), P(i, j, top[i, j]), P(i, j + 1, top[i, j + 1]), P(i, j + 1, 0.0))
        i = gh - 1
        quad(P(i, j + 1, 0.0), P(i, j + 1, top[i, j + 1]), P(i, j, top[i, j]), P(i, j, 0.0))
    for i in range(gh - 1):
        j = 0
        quad(P(i + 1, j, 0.0), P(i + 1, j, top[i + 1, j]), P(i, j, top[i, j]), P(i, j, 0.0))
        j = gw - 1
        quad(P(i, j, 0.0), P(i, j, top[i, j]), P(i + 1, j, top[i + 1, j]), P(i + 1, j, 0.0))

    arr = np.array(tris, dtype=np.float32)  # (T, 3, 3)
    n = np.cross(arr[:, 1] - arr[:, 0], arr[:, 2] - arr[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(ln > 0, n / np.maximum(ln, 1e-12), 0).astype(np.float32)
    rec = np.zeros(len(arr), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"] = n
    rec["v"] = arr
    with open(path, "wb") as f:
        f.write(b"CraftLab heightmap STL".ljust(80, b" "))
        f.write(struct.pack("<I", len(arr)))
        f.write(rec.tobytes())
    return len(arr)


# --------------------------------------------------------------------------
# material preview ("production preview")
# --------------------------------------------------------------------------
MATERIALS = {
    # name: (base RGB, grain RGB, burn RGB, grain strength)
    "basswood": ((0.89, 0.78, 0.60), (0.80, 0.66, 0.47), (0.24, 0.13, 0.06), 0.6),
    "walnut": ((0.47, 0.32, 0.20), (0.36, 0.23, 0.14), (0.12, 0.07, 0.04), 0.7),
    "bamboo": ((0.86, 0.74, 0.50), (0.78, 0.63, 0.40), (0.30, 0.17, 0.07), 0.5),
    "cork": ((0.74, 0.56, 0.38), (0.62, 0.45, 0.29), (0.25, 0.15, 0.08), 0.9),
    "leather": ((0.55, 0.33, 0.18), (0.48, 0.28, 0.15), (0.16, 0.08, 0.04), 0.3),
    "cardstock": ((0.97, 0.96, 0.93), (0.95, 0.94, 0.90), (0.30, 0.22, 0.15), 0.1),
    "slate": ((0.20, 0.21, 0.22), (0.17, 0.18, 0.19), (0.78, 0.78, 0.76), 0.4),
    "black_acrylic": ((0.05, 0.05, 0.06), (0.05, 0.05, 0.06), (0.85, 0.85, 0.85), 0.0),
    "black_anodized_aluminum": ((0.10, 0.10, 0.11), (0.12, 0.12, 0.13), (0.88, 0.88, 0.88), 0.05),
    "clear_acrylic": ((0.86, 0.90, 0.92), (0.84, 0.88, 0.90), (0.97, 0.98, 0.99), 0.0),
}


def material_preview(engraving: np.ndarray, material: str = "basswood", seed: int = 7) -> np.ndarray:
    """Simulate the engraving on a material. Input: gray image, black = laser."""
    base, grain, burn, gs = MATERIALS[material]
    g = gray_of(engraving) if engraving.ndim == 3 else engraving
    h, w = g.shape
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    noise = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), max(h, w) / 150)
    noise /= (np.abs(noise).max() + 1e-6)
    rings = 0.5 + 0.5 * np.sin((yy / max(h, 1)) * 60.0 + noise * 6.0 + np.sin(xx / max(w, 1) * 3.0) * 2.0)
    t = (rings * gs)[..., None]
    tex = np.array(base)[None, None] * (1 - t) + np.array(grain)[None, None] * t
    fine = rng.standard_normal((h, w, 1)).astype(np.float32) * 0.015
    tex = np.clip(tex + fine, 0, 1)
    burn_amt = (1.0 - g)[..., None]
    # slight scorch halo for organic materials
    out = tex * (1 - burn_amt) + np.array(burn)[None, None] * burn_amt
    return np.clip(out, 0, 1).astype(np.float32)
