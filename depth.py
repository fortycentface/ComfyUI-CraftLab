"""
CraftLab depth-map cleanup (numpy / OpenCV only).

Model output (Depth Anything 3, Depth Anything V2, an AI-painted relief...) goes in;
a clean, relief-ready height map comes out. Convention throughout: 1.0 = nearest / highest.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import craft_cv as cv


# ---------------------------------------------------------------------------- basics
def as_depth(img: np.ndarray) -> np.ndarray:
    """IMAGE (H,W,3) or (H,W) -> float32 (H,W)."""
    d = cv.gray_of(img) if img.ndim == 3 else img
    d = d.astype(np.float32)
    bad = ~np.isfinite(d)
    if bad.any():
        d[bad] = np.nanmedian(np.where(bad, np.nan, d))
    return d


def resize_to(d: np.ndarray, hw) -> np.ndarray:
    h, w = hw
    if d.shape[:2] == (h, w):
        return d
    interp = cv2.INTER_CUBIC if d.shape[0] < h else cv2.INTER_AREA
    return cv2.resize(d, (w, h), interpolation=interp).astype(np.float32)


def robust_normalize(d: np.ndarray, mask: np.ndarray | None = None, low_pct=1.0, high_pct=99.0) -> np.ndarray:
    sel = (mask >= 0.5) if mask is not None and (mask >= 0.5).sum() > 100 else np.ones_like(d, bool)
    lo, hi = np.percentile(d[sel], [low_pct, high_pct])
    return np.clip((d - lo) / max(float(hi - lo), 1e-6), 0, 1).astype(np.float32)


def robust_align(src: np.ndarray, ref: np.ndarray, mask: np.ndarray | None = None, iters: int = 3):
    """Least-squares scale/shift so a*src+b ~ ref (scale may be negative = auto flip).
    Trims the worst 10 % residuals each iteration."""
    sel = np.ones_like(src, bool) if mask is None else (mask >= 0.5)
    if sel.sum() < 100:
        sel = np.ones_like(src, bool)
    x = src[sel].astype(np.float64)
    y = ref[sel].astype(np.float64)
    if x.size > 400_000:
        idx = np.random.default_rng(0).choice(x.size, 400_000, replace=False)
        x, y = x[idx], y[idx]
    keep = np.ones_like(x, bool)
    a, b = 1.0, 0.0
    for _ in range(iters):
        A = np.stack([x[keep], np.ones(keep.sum())], 1)
        sol, *_ = np.linalg.lstsq(A, y[keep], rcond=None)
        a, b = float(sol[0]), float(sol[1])
        r = np.abs(a * x + b - y)
        keep = r <= np.percentile(r, 90)
    return a, b


def _gauss(d: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return d
    return cv2.GaussianBlur(d, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


# ---------------------------------------------------------------------------- fusion
def fuse(base: np.ndarray, detail: np.ndarray, mode: str = "detail_transfer", mask: np.ndarray | None = None,
         sigma_pct: float = 1.0, strength: float = 1.0, weight: float = 0.5) -> np.ndarray:
    """Combine two depth estimates at the detail map's resolution.

    detail_transfer: global shape from `base` (e.g. low-res, stable) + fine detail from `detail`
                     (e.g. high-res or AI-painted). Frequencies split at sigma_pct % of the long side.
    blend:           weighted average after aligning `detail` to `base`.
    """
    H, W = detail.shape[:2]
    m = resize_to(mask, (H, W)) if mask is not None else None
    b = robust_normalize(resize_to(base, (H, W)), m)
    a, c = robust_align(detail, b, m)
    d = (a * detail + c).astype(np.float32)
    if mode == "blend":
        out = (1 - weight) * b + weight * d
    else:
        sigma = max(1.0, sigma_pct / 100.0 * max(H, W))
        out = _gauss(b, sigma) + strength * (d - _gauss(d, sigma))
    return out.astype(np.float32)


# ---------------------------------------------------------------------------- edge-aware refinement
def guided_filter(guide: np.ndarray, src: np.ndarray, r: int, eps: float) -> np.ndarray:
    """He et al. guided filter (gray guide). Snaps depth edges to image edges, smooths flat areas."""
    if r <= 0:
        return src
    k = (2 * r + 1, 2 * r + 1)
    I, p = guide.astype(np.float32), src.astype(np.float32)
    mI = cv2.boxFilter(I, -1, k)
    mp = cv2.boxFilter(p, -1, k)
    cIp = cv2.boxFilter(I * p, -1, k) - mI * mp
    vI = cv2.boxFilter(I * I, -1, k) - mI * mI
    a = cIp / (vI + eps)
    b = mp - a * mI
    return (cv2.boxFilter(a, -1, k) * I + cv2.boxFilter(b, -1, k)).astype(np.float32)


def remove_tilt(d: np.ndarray, mask: np.ndarray | None, strength: float) -> np.ndarray:
    """Subtract a best-fit plane (camera looking at the subject at an angle)."""
    if strength <= 0:
        return d
    H, W = d.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    sel = np.ones_like(d, bool) if mask is None else (mask >= 0.5)
    step = max(1, int(np.sqrt(sel.sum() / 50_000)))
    s = sel[::step, ::step]
    A = np.stack([xx[::step, ::step][s], yy[::step, ::step][s], np.ones(s.sum(), np.float32)], 1)
    coef, *_ = np.linalg.lstsq(A, d[::step, ::step][s], rcond=None)
    plane = coef[0] * xx + coef[1] * yy
    plane -= plane[sel].mean() if sel.any() else plane.mean()
    return (d - strength * plane).astype(np.float32)


def relief_compress(d: np.ndarray, mask: np.ndarray | None, compress: float, detail_boost: float,
                    sigma: float) -> np.ndarray:
    """Bas-relief style: squash large depth jumps, keep (or boost) surface detail."""
    if compress == 1.0 and detail_boost == 1.0:
        return d
    sel = np.ones_like(d, bool) if mask is None else (mask >= 0.5)
    if mask is None or sel.all():
        low = _gauss(d, sigma)
    else:  # mask-aware blur so the background does not leak in as a ring at the subject's edge
        mf = sel.astype(np.float32)
        low = _gauss(d * mf, sigma) / np.maximum(_gauss(mf, sigma), 1e-4)
        low = np.where(sel, low, d)
    mu = float(low[sel].mean()) if sel.any() else float(low.mean())
    return (mu + (low - mu) * compress + (d - low) * detail_boost).astype(np.float32)


def clean(depth: np.ndarray, guide: np.ndarray | None = None, mask: np.ndarray | None = None, *,
          orient: str = "auto", low_pct: float = 1.0, high_pct: float = 99.0, speckle_px: int = 3,
          edge_radius: int = 8, edge_eps: float = 1e-3, tilt: float = 0.0, compress: float = 1.0,
          detail_boost: float = 1.0, background: str = "flat", background_level: float = 0.0,
          falloff_px: int = 0, gamma: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Full cleanup. Returns (depth 0..1 with 1 = near, mask)."""
    H, W = (guide.shape[:2] if guide is not None else depth.shape[:2])
    d = resize_to(as_depth(depth), (H, W))
    m = resize_to(mask.astype(np.float32), (H, W)) if mask is not None else np.ones((H, W), np.float32)
    sel = m >= 0.5
    has_mask = 100 < sel.sum() < sel.size - 100

    # 1. orientation: the subject should be nearer (brighter) than its surroundings
    if orient == "invert":
        d = -d
    elif orient == "auto" and has_mask:
        ring = (cv2.dilate(sel.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & ~sel
        if ring.sum() > 50 and np.median(d[sel]) < np.median(d[ring]):
            d = -d
    d = robust_normalize(d, m if has_mask else None, low_pct, high_pct)

    # 2. speckle removal
    if speckle_px and speckle_px >= 3:
        k = int(speckle_px) | 1
        d = _median_f32(d, k)

    # 3. edge snapping to the photo
    if guide is not None and edge_radius > 0:
        g = cv.gray_of(guide).astype(np.float32)
        d = guided_filter(g, d, int(edge_radius), float(edge_eps))

    # 4. tilt removal and 5. relief compression
    d = remove_tilt(d, m if has_mask else None, tilt)
    d = relief_compress(d, m if has_mask else None, compress, detail_boost, sigma=max(H, W) / 40.0)
    d = robust_normalize(d, m if has_mask else None, 0.5, 99.5)

    # 6. background
    if has_mask and background != "keep":
        if background == "fade" and falloff_px > 0:
            # subject rises out of the background over falloff_px (a bevel instead of a cliff)
            dist = cv2.distanceTransform(sel.astype(np.uint8), cv2.DIST_L2, 5)
            ramp = np.clip(dist / float(falloff_px), 0, 1)
            ramp = ramp * ramp * (3 - 2 * ramp)  # smoothstep
            d = background_level + (d - background_level) * ramp
            d = np.where(sel, d, background_level)
        else:
            soft = np.clip(m, 0, 1)
            d = d * soft + background_level * (1 - soft)
    if gamma != 1.0:
        d = np.power(np.clip(d, 0, 1), 1.0 / max(gamma, 1e-3))
    return np.clip(d, 0, 1).astype(np.float32), m.astype(np.float32)


def _median_f32(d: np.ndarray, k: int) -> np.ndarray:
    """Median filter that keeps float precision (an 8-bit median would band the depth).
    OpenCV only does float medians up to 5x5, so larger sizes repeat 5x5 passes."""
    d = d.astype(np.float32)
    if k <= 5:
        return cv2.medianBlur(d, k)
    for _ in range(int(np.ceil((k - 1) / 4))):
        d = cv2.medianBlur(d, 5)
    return d


# ---------------------------------------------------------------------------- previews
def shaded(d: np.ndarray, height_scale: float = 40.0, light_deg: float = 135.0, elev_deg: float = 45.0,
           tint=(0.86, 0.80, 0.70)) -> np.ndarray:
    """Render the height map as a lit clay relief (the fastest way to judge a depth map)."""
    H, W = d.shape
    s = height_scale * max(H, W) / 1000.0
    gy, gx = np.gradient(d * s * 10)
    n = np.dstack([-gx, -gy, np.ones_like(d)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    az, el = np.radians(light_deg), np.radians(elev_deg)
    L = np.array([np.cos(az) * np.cos(el), -np.sin(az) * np.cos(el), np.sin(el)])
    diff = np.clip((n * L).sum(2), 0, 1)
    Hh = L + np.array([0, 0, 1.0])
    Hh /= np.linalg.norm(Hh)
    spec = np.clip((n * Hh).sum(2), 0, 1) ** 40
    col = np.array(tint)[None, None] * (0.25 + 0.75 * diff[..., None]) + 0.15 * spec[..., None]
    return np.clip(col, 0, 1).astype(np.float32)


def colorize(d: np.ndarray) -> np.ndarray:
    u8 = cv.to_u8(d)
    cm = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)
    return cv.to_f32(cv2.cvtColor(cv2.applyColorMap(u8, cm), cv2.COLOR_BGR2RGB))
