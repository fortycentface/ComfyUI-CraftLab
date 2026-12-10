"""
CraftLab Shape Trace: an Illustrator-"Shapes"-style vectoriser (numpy / OpenCV).

For every traced region it tries, in order:
  circle -> ellipse -> rectangle / rounded rectangle -> straight-edged polygon -> smooth Bezier curve
and emits real SVG primitives (<circle>, <ellipse>, <rect rx>, <polygon>) when they fit within the
tolerance, otherwise a path of cubic Beziers with few anchors (Schneider's curve fitting, split at
detected corners). Regions with holes become compound paths (fill-rule evenodd).
All geometry is in pixel units of the input bitmap.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from . import craft_cv as cv

SHAPE_COLORS = {"circle": (230, 40, 70), "ellipse": (245, 130, 30), "rect": (40, 110, 230),
                "rounded_rect": (0, 170, 200), "polygon": (40, 170, 70), "curve": (120, 120, 120)}


# ---------------------------------------------------------------------------- contours
def _smooth_closed(pts: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0 or len(pts) < 8:
        return pts.astype(np.float64)
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.concatenate([pts[-r:], pts, pts[:r]]).astype(np.float64)
    return np.stack([np.convolve(pad[:, 0], k, "valid"), np.convolve(pad[:, 1], k, "valid")], 1)


def _resample(pts: np.ndarray, step: float = 1.0) -> np.ndarray:
    """Even spacing along a closed polyline."""
    closed = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    L = seg.sum()
    if L < 3 * step:
        return pts
    s = np.concatenate([[0], np.cumsum(seg)])
    n = max(8, int(L / step))
    t = np.linspace(0, L, n, endpoint=False)
    return np.stack([np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])], 1)


def _poly_area(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _offset(p: np.ndarray, d: float, grow: bool) -> np.ndarray:
    """Move a closed contour by d px along its normals: grow=True enlarges the enclosed area."""
    if len(p) < 4 or d == 0:
        return p
    t = np.roll(p, -1, 0) - np.roll(p, 1, 0)
    n = np.stack([t[:, 1], -t[:, 0]], 1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    q = p + d * n
    if (abs(_poly_area(q)) > abs(_poly_area(p))) != grow:
        q = p - d * n
    return q


def region_contours(binary: np.ndarray, min_area: float, smooth_sigma: float = 1.0):
    """[(outer_pts, [hole_pts, ...]), ...] with sub-pixel smoothed points (x, y)."""
    b = (binary > 0).astype(np.uint8)
    cnts, hier = cv2.findContours(b, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = []
    if hier is None:
        return out
    hier = hier[0]
    for i, c in enumerate(cnts):
        if hier[i][3] != -1:  # holes are collected from their parent
            continue
        if cv2.contourArea(c) < min_area:
            continue
        # OpenCV contours run through the centres of the boundary pixels, half a pixel inside the real
        # edge: push outlines out by 0.5 px (and holes in by 0.5 px) so strokes keep their true width.
        outer = _offset(_resample(_smooth_closed(c[:, 0, :].astype(np.float64) + 0.5, smooth_sigma)), 0.5, True)
        holes = []
        j = hier[i][2]
        while j != -1:
            if cv2.contourArea(cnts[j]) >= max(1.5, min_area * 0.05):
                hp = _resample(_smooth_closed(cnts[j][:, 0, :].astype(np.float64) + 0.5, smooth_sigma))
                holes.append(_offset(hp, 0.5, False))
            j = hier[j][0]
        out.append((outer, holes))
    return out


# ---------------------------------------------------------------------------- primitive fits
def _snap_angle(deg: float, snap: float) -> float:
    if snap <= 0:
        return deg
    for target in range(-180, 181, 45):
        if abs(deg - target) <= snap:
            return float(target)
    return deg


def fit_circle(p, tol):
    x, y = p[:, 0], p[:, 1]
    A = np.stack([x, y, np.ones_like(x)], 1)
    b = -(x * x + y * y)
    try:
        D, E, F = np.linalg.lstsq(A, b, rcond=None)[0]
    except np.linalg.LinAlgError:
        return None
    cx, cy = -D / 2, -E / 2
    r2 = cx * cx + cy * cy - F
    if r2 <= 0:
        return None
    r = math.sqrt(r2)
    d = np.abs(np.hypot(x - cx, y - cy) - r)
    if d.max() <= tol * 1.3 and d.mean() <= tol * 0.45 and r > 2:
        return {"type": "circle", "cx": cx, "cy": cy, "r": r, "err": float(d.mean())}
    return None


def fit_ellipse(p, tol, snap):
    if len(p) < 6:
        return None
    (cx, cy), (w, h), ang = cv2.fitEllipse(p.astype(np.float32))
    a, b = w / 2, h / 2
    if min(a, b) < 2:
        return None
    t = math.radians(ang)
    dx, dy = p[:, 0] - cx, p[:, 1] - cy
    u = dx * math.cos(t) + dy * math.sin(t)
    v = -dx * math.sin(t) + dy * math.cos(t)
    rs = np.sqrt((u / a) ** 2 + (v / b) ** 2)
    d = np.abs(rs - 1) * np.hypot(u, v) / np.maximum(rs, 1e-6)
    if d.max() <= tol * 1.3 and d.mean() <= tol * 0.45:
        return {"type": "ellipse", "cx": cx, "cy": cy, "rx": a, "ry": b, "angle": _snap_angle(ang, snap),
                "err": float(d.mean())}
    return None


def _box_sdf(u, v, hw, hh, r=0.0):
    qx, qy = np.abs(u) - (hw - r), np.abs(v) - (hh - r)
    outside = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
    inside = np.minimum(np.maximum(qx, qy), 0)
    return outside + inside - r


def fit_rect(p, tol, snap, area):
    (cx, cy), (w, h), ang = cv2.minAreaRect(p.astype(np.float32))
    if min(w, h) < 3:
        return None
    ang = _snap_angle(ang, snap)
    t = math.radians(ang)
    dx, dy = p[:, 0] - cx, p[:, 1] - cy
    u = dx * math.cos(t) + dy * math.sin(t)
    v = -dx * math.sin(t) + dy * math.cos(t)
    hw, hh = w / 2, h / 2
    # corner radius from the missing area: A = w*h - (4 - pi) r^2
    deficit = max(0.0, w * h - area)
    r = math.sqrt(deficit / (4 - math.pi)) if deficit > 0 else 0.0
    r = min(r, min(hw, hh))
    best = None
    for rr, kind in ((0.0, "rect"), (r, "rounded_rect")):
        if kind == "rounded_rect" and rr < tol:
            continue
        d = np.abs(_box_sdf(u, v, hw, hh, rr))
        if d.max() <= tol * 1.6 and d.mean() <= tol * 0.5:
            cand = {"type": kind, "cx": cx, "cy": cy, "w": w, "h": h, "angle": ang, "r": rr, "err": float(d.mean())}
            if best is None or cand["err"] < best["err"]:
                best = cand
    return best


def _line_intersect(p1, d1, p2, d2):
    A = np.array([[d1[0], -d2[0]], [d1[1], -d2[1]]])
    if abs(np.linalg.det(A)) < 1e-9:
        return None
    t = np.linalg.solve(A, p2 - p1)[0]
    return p1 + t * d1


def fit_polygon(p, tol, max_vertices, snap):
    approx = cv2.approxPolyDP(p.astype(np.float32).reshape(-1, 1, 2), tol, True)[:, 0, :].astype(np.float64)
    n = len(approx)
    if n < 3 or n > max_vertices:
        return None
    # assign contour points to edges, refit each edge as a line, intersect neighbours -> crisp corners
    idx = [int(np.argmin(np.hypot(p[:, 0] - a[0], p[:, 1] - a[1]))) for a in approx]
    lines = []
    for k in range(n):
        i0, i1 = idx[k], idx[(k + 1) % n]
        seg = p[i0:i1 + 1] if i0 <= i1 else np.vstack([p[i0:], p[:i1 + 1]])
        if len(seg) < 2:
            return None
        inner = seg[max(1, len(seg) // 8): len(seg) - max(1, len(seg) // 8)] if len(seg) > 8 else seg
        vx, vy, x0, y0 = cv2.fitLine(inner.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        ang = math.degrees(math.atan2(vy, vx))
        sa = _snap_angle(ang, snap)
        d = np.array([math.cos(math.radians(sa)), math.sin(math.radians(sa))])
        c = inner.mean(0) if sa != ang else np.array([x0, y0])
        lines.append((c, d))
    verts = []
    for k in range(n):
        q = _line_intersect(lines[k - 1][0], lines[k - 1][1], lines[k][0], lines[k][1])
        if q is None or np.hypot(*(q - approx[k])) > 4 * tol + 2:
            q = approx[k]
        verts.append(q)
    verts = np.array(verts)
    # verify: every contour point within tolerance of the polygon outline
    poly = verts.astype(np.float32).reshape(-1, 1, 2)
    d = np.abs([cv2.pointPolygonTest(poly, (float(x), float(y)), True) for x, y in p[::max(1, len(p) // 400)]])
    if d.max() <= tol * 1.6 and d.mean() <= tol * 0.6:
        return {"type": "polygon", "points": verts, "err": float(d.mean())}
    return None


# ---------------------------------------------------------------------------- Bezier fitting
def _bez(ctrl, t):
    t = t[:, None]
    mt = 1 - t
    return mt ** 3 * ctrl[0] + 3 * mt ** 2 * t * ctrl[1] + 3 * mt * t ** 2 * ctrl[2] + t ** 3 * ctrl[3]


def _bez_d1(ctrl, t):
    t = t[:, None]
    mt = 1 - t
    return 3 * mt ** 2 * (ctrl[1] - ctrl[0]) + 6 * mt * t * (ctrl[2] - ctrl[1]) + 3 * t ** 2 * (ctrl[3] - ctrl[2])


def _bez_d2(ctrl, t):
    t = t[:, None]
    return 6 * (1 - t) * (ctrl[2] - 2 * ctrl[1] + ctrl[0]) + 6 * t * (ctrl[3] - 2 * ctrl[2] + ctrl[1])


def _chord_params(pts):
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    return d / d[-1] if d[-1] > 0 else np.linspace(0, 1, len(pts))


def _gen_bezier(pts, u, t1, t2):
    p0, p3 = pts[0], pts[-1]
    A1 = (3 * (1 - u) ** 2 * u)[:, None] * t1
    A2 = (3 * (1 - u) * u ** 2)[:, None] * t2
    C = np.array([[np.sum(A1 * A1), np.sum(A1 * A2)], [np.sum(A1 * A2), np.sum(A2 * A2)]])
    tmp = pts - _bez(np.array([p0, p0, p3, p3]), u)
    X = np.array([np.sum(A1 * tmp), np.sum(A2 * tmp)])
    det = C[0, 0] * C[1, 1] - C[0, 1] * C[1, 0]
    seg = np.linalg.norm(p3 - p0)
    if abs(det) > 1e-12:
        a1 = (X[0] * C[1, 1] - X[1] * C[0, 1]) / det
        a2 = (C[0, 0] * X[1] - C[1, 0] * X[0]) / det
    else:
        a1 = a2 = seg / 3
    eps = 1e-6 * seg
    if a1 < eps or a2 < eps:
        a1 = a2 = seg / 3
    return np.array([p0, p0 + t1 * a1, p3 + t2 * a2, p3])


def _reparam(ctrl, pts, u):
    d = _bez(ctrl, u) - pts
    d1, d2 = _bez_d1(ctrl, u), _bez_d2(ctrl, u)
    num = (d * d1).sum(1)
    den = (d1 * d1).sum(1) + (d * d2).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        nu = np.where(np.abs(den) > 1e-12, u - num / den, u)
    return np.clip(nu, 0, 1)


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def fit_cubic(pts, t1, t2, err, depth=0):
    """Schneider (Graphics Gems, 1990): recursive cubic Bezier fit. Returns list of 4x2 control arrays."""
    if len(pts) == 2 or depth > 12:
        dist = np.linalg.norm(pts[-1] - pts[0]) / 3
        return [np.array([pts[0], pts[0] + t1 * dist, pts[-1] + t2 * dist, pts[-1]])]
    u = _chord_params(pts)
    ctrl = _gen_bezier(pts, u, t1, t2)
    d = np.linalg.norm(_bez(ctrl, u) - pts, axis=1)
    mx, split = d.max(), int(np.argmax(d))
    if mx < err:
        return [ctrl]
    if mx < err * 4:
        for _ in range(20):
            u = _reparam(ctrl, pts, u)
            ctrl = _gen_bezier(pts, u, t1, t2)
            d = np.linalg.norm(_bez(ctrl, u) - pts, axis=1)
            mx, split = d.max(), int(np.argmax(d))
            if mx < err:
                return [ctrl]
    split = min(max(split, 1), len(pts) - 2)
    tc = _unit(pts[split - 1] - pts[split + 1])
    return fit_cubic(pts[:split + 1], t1, tc, err, depth + 1) + fit_cubic(pts[split:], -tc, t2, err, depth + 1)


def find_corners(p, angle_deg, k=None):
    n = len(p)
    k = k or max(3, min(12, n // 30))
    if n < 4 * k:
        return []
    a = p - np.roll(p, k, 0)
    b = np.roll(p, -k, 0) - p
    cosang = (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-9)
    turn = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    cand = np.where(turn > angle_deg)[0]
    corners = []
    for i in cand:  # non-max suppression in a +-k window
        w = turn[np.arange(i - k, i + k + 1) % n]
        if turn[i] >= w.max() and (not corners or (i - corners[-1]) % n > k):
            corners.append(int(i))
    if len(corners) > 1 and (corners[0] + n - corners[-1]) <= k:
        corners.pop()
    return corners


def fit_curve(p, err, corner_deg):
    """Closed contour -> list of cubic Beziers (corners kept sharp, smooth elsewhere)."""
    n = len(p)
    corners = find_corners(p, corner_deg)
    segs = []
    if not corners:
        # smooth closed curve: split at two opposite points, matching tangents
        i0, i1 = 0, n // 2
        for a, b in ((i0, i1), (i1, n)):
            seg = np.vstack([p[a:b], p[b % n:b % n + 1]])
            t_start = _unit(p[(a + 1) % n] - p[a - 1])
            t_end = _unit(p[(b - 1) % n] - p[(b + 1) % n])
            segs += fit_cubic(seg, t_start, t_end, err)
        return segs
    m = len(corners)
    for j in range(m):
        a, b = corners[j], corners[(j + 1) % m]
        seg = p[a:b + 1] if a < b else np.vstack([p[a:], p[:b + 1]])
        if len(seg) < 2:
            continue
        kk = min(4, len(seg) - 1)
        t_start = _unit(seg[kk] - seg[0])
        t_end = _unit(seg[-1 - kk] - seg[-1])
        segs += fit_cubic(seg, t_start, t_end, err)
    return segs


# ---------------------------------------------------------------------------- per-contour classification
def _area_ok(shape_area: float, area: float, perimeter: float, tol: float) -> bool:
    """The primitive must cover the same area as the region (a thin arc sliver is not a circle).
    Allowed slack: the tolerance band along the outline, and at least 4 %."""
    slack = max(0.04 * area, perimeter * tol)
    return abs(shape_area - area) <= slack


def classify(p, tol, opts) -> dict:
    area = abs(cv2.contourArea(p.astype(np.float32)))
    per = float(np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1).sum())
    # tolerance relative to the shape's size: small glyphs (a "1", a dot) must not snap to ellipses
    tol = min(tol, max(0.35, 0.045 * math.sqrt(max(area, 1.0))))
    allow = opts.get("allow", {"circle", "ellipse", "rect", "rounded_rect", "polygon"})
    snap = opts.get("snap_deg", 2.0)
    if "circle" in allow:
        s = fit_circle(p, tol)
        if s and _area_ok(math.pi * s["r"] ** 2, area, per, tol):
            return s
    if "ellipse" in allow:
        s = fit_ellipse(p, tol, snap)
        if s and not _area_ok(math.pi * s["rx"] * s["ry"], area, per, tol):
            s = None
        if s:
            # nearly round ellipse -> circle
            if abs(s["rx"] - s["ry"]) <= tol and "circle" in allow:
                return {"type": "circle", "cx": s["cx"], "cy": s["cy"], "r": (s["rx"] + s["ry"]) / 2, "err": s["err"]}
            return s
    if "rect" in allow or "rounded_rect" in allow:
        s = fit_rect(p, tol, snap, area)
        if s and (s["type"] in allow) and _area_ok(s["w"] * s["h"] - (4 - math.pi) * s["r"] ** 2, area, per, tol):
            return s
    if "polygon" in allow:
        s = fit_polygon(p, tol, opts.get("max_vertices", 12), snap)
        if s:
            return s
    return {"type": "curve", "beziers": fit_curve(p, opts.get("curve_error", tol * 1.2),
                                                   opts.get("corner_deg", 55.0))}


# ---------------------------------------------------------------------------- SVG + raster output
def _f(v):
    return f"{v:.2f}".rstrip("0").rstrip(".")


def _rect_corners(s):
    t = math.radians(s["angle"])
    c, si = math.cos(t), math.sin(t)
    hw, hh = s["w"] / 2, s["h"] / 2
    return c, si, hw, hh


def to_path_d(s) -> str:
    t = s["type"]
    if t == "circle":
        cx, cy, r = s["cx"], s["cy"], s["r"]
        return (f"M{_f(cx + r)},{_f(cy)} A{_f(r)},{_f(r)} 0 1 0 {_f(cx - r)},{_f(cy)} "
                f"A{_f(r)},{_f(r)} 0 1 0 {_f(cx + r)},{_f(cy)} Z")
    if t == "ellipse":
        th = math.radians(s["angle"])
        ex, ey = s["rx"] * math.cos(th), s["rx"] * math.sin(th)
        return (f"M{_f(s['cx'] + ex)},{_f(s['cy'] + ey)} A{_f(s['rx'])},{_f(s['ry'])} {_f(s['angle'])} 1 0 "
                f"{_f(s['cx'] - ex)},{_f(s['cy'] - ey)} A{_f(s['rx'])},{_f(s['ry'])} {_f(s['angle'])} 1 0 "
                f"{_f(s['cx'] + ex)},{_f(s['cy'] + ey)} Z")
    if t in ("rect", "rounded_rect"):
        c, si, hw, hh = _rect_corners(s)
        r = s.get("r", 0.0)
        P = lambda u, v: (s["cx"] + u * c - v * si, s["cy"] + u * si + v * c)
        if r <= 0.01:
            pts = [P(-hw, -hh), P(hw, -hh), P(hw, hh), P(-hw, hh)]
            return "M" + " L".join(f"{_f(x)},{_f(y)}" for x, y in pts) + " Z"
        x0, y0 = P(-hw + r, -hh)
        d = [f"M{_f(x0)},{_f(y0)}"]
        corners = [((hw - r, -hh), (hw, -hh + r)), ((hw, hh - r), (hw - r, hh)), ((-hw + r, hh), (-hw, hh - r)),
                   ((-hw, -hh + r), (-hw + r, -hh))]
        for (lx, ly), (ax, ay) in corners:
            X, Y = P(lx, ly)
            d.append(f"L{_f(X)},{_f(Y)}")
            X, Y = P(ax, ay)
            d.append(f"A{_f(r)},{_f(r)} 0 0 1 {_f(X)},{_f(Y)}")
        return " ".join(d) + " Z"
    if t == "polygon":
        return "M" + " L".join(f"{_f(x)},{_f(y)}" for x, y in s["points"]) + " Z"
    bz = s["beziers"]
    d = [f"M{_f(bz[0][0][0])},{_f(bz[0][0][1])}"]
    for b in bz:
        d.append(f"C{_f(b[1][0])},{_f(b[1][1])} {_f(b[2][0])},{_f(b[2][1])} {_f(b[3][0])},{_f(b[3][1])}")
    return " ".join(d) + " Z"


def to_element(s, fill: str) -> str:
    """Native SVG primitive when possible (editable live shape), else a path."""
    t = s["type"]
    if t == "circle":
        return f'<circle cx="{_f(s["cx"])}" cy="{_f(s["cy"])}" r="{_f(s["r"])}" fill="{fill}"/>'
    if t == "ellipse":
        rot = f' transform="rotate({_f(s["angle"])} {_f(s["cx"])} {_f(s["cy"])})"' if abs(s["angle"]) > 0.01 else ""
        return (f'<ellipse cx="{_f(s["cx"])}" cy="{_f(s["cy"])}" rx="{_f(s["rx"])}" ry="{_f(s["ry"])}"'
                f'{rot} fill="{fill}"/>')
    if t in ("rect", "rounded_rect"):
        x, y = s["cx"] - s["w"] / 2, s["cy"] - s["h"] / 2
        rot = f' transform="rotate({_f(s["angle"])} {_f(s["cx"])} {_f(s["cy"])})"' if abs(s["angle"]) > 0.01 else ""
        rx = f' rx="{_f(s["r"])}"' if s.get("r", 0) > 0.01 else ""
        return (f'<rect x="{_f(x)}" y="{_f(y)}" width="{_f(s["w"])}" height="{_f(s["h"])}"{rx}{rot} '
                f'fill="{fill}"/>')
    if t == "polygon":
        pts = " ".join(f"{_f(x)},{_f(y)}" for x, y in s["points"])
        return f'<polygon points="{pts}" fill="{fill}"/>'
    return f'<path d="{to_path_d(s)}" fill="{fill}"/>'


def sample(s, n=180) -> np.ndarray:
    """Polyline of a shape, for raster previews."""
    t = s["type"]
    if t == "circle":
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        return np.stack([s["cx"] + s["r"] * np.cos(a), s["cy"] + s["r"] * np.sin(a)], 1)
    if t == "ellipse":
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        th = math.radians(s["angle"])
        x, y = s["rx"] * np.cos(a), s["ry"] * np.sin(a)
        return np.stack([s["cx"] + x * math.cos(th) - y * math.sin(th), s["cy"] + x * math.sin(th) + y * math.cos(th)], 1)
    if t in ("rect", "rounded_rect"):
        c, si, hw, hh = _rect_corners(s)
        r = s.get("r", 0.0)
        pts = []
        if r <= 0.01:
            loc = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
        else:
            loc = []
            for (ccx, ccy, a0) in ((hw - r, -hh + r, -90), (hw - r, hh - r, 0), (-hw + r, hh - r, 90),
                                   (-hw + r, -hh + r, 180)):
                for a in np.radians(np.linspace(a0, a0 + 90, 12)):
                    loc.append((ccx + r * math.cos(a), ccy + r * math.sin(a)))
        for u, v in loc:
            pts.append((s["cx"] + u * c - v * si, s["cy"] + u * si + v * c))
        return np.array(pts)
    if t == "polygon":
        return np.asarray(s["points"])
    tt = np.linspace(0, 1, 16)
    return np.vstack([_bez(b, tt) for b in s["beziers"]])


# ---------------------------------------------------------------------------- whole-bitmap tracing
def trace(binary: np.ndarray, tol: float = 1.5, min_area: float = 30, opts: dict | None = None):
    """-> list of {"outer": shape, "holes": [shape...]}"""
    opts = opts or {}
    items = []
    for outer, holes in region_contours(binary, min_area, opts.get("smooth_sigma", 1.0)):
        items.append({"outer": classify(outer, tol, opts), "holes": [classify(h, tol, opts) for h in holes]})
    return items


def items_to_svg_body(items, fill="#000000", group_id=None) -> str:
    parts = []
    for it in items:
        if not it["holes"]:
            parts.append(to_element(it["outer"], fill))
        else:  # compound path keeps holes as holes
            d = " ".join([to_path_d(it["outer"])] + [to_path_d(h) for h in it["holes"]])
            parts.append(f'<path d="{d}" fill="{fill}" fill-rule="evenodd"/>')
    body = "\n".join(parts)
    return f'<g id="{group_id}">\n{body}\n</g>' if group_id else body


def render(items, shape_hw, fill_rgb=(0, 0, 0), canvas=None, scale=1.0) -> np.ndarray:
    H, W = shape_hw
    img = canvas if canvas is not None else np.full((H, W, 3), 255, np.uint8)
    col = tuple(int(c) for c in fill_rgb)
    for it in items:
        polys = [np.round(sample(it["outer"]) * scale * 4).astype(np.int32)]
        polys += [np.round(sample(h) * scale * 4).astype(np.int32) for h in it["holes"]]
        cv2.fillPoly(img, polys, col, cv2.LINE_AA, shift=2)
    return img


def render_types(items, shape_hw, base=None, thickness=2) -> np.ndarray:
    """Outline view coloured by detected shape type."""
    H, W = shape_hw
    img = base.copy() if base is not None else np.full((H, W, 3), 255, np.uint8)
    for it in items:
        for s in [it["outer"]] + it["holes"]:
            pts = np.round(sample(s) * 4).astype(np.int32)
            cv2.polylines(img, [pts], True, SHAPE_COLORS[s["type"]], thickness, cv2.LINE_AA, shift=2)
            if s["type"] == "curve":
                for b in s["beziers"]:
                    cv2.circle(img, (int(b[0][0]), int(b[0][1])), max(2, thickness + 1), (60, 60, 60), -1,
                               cv2.LINE_AA)
    y = 22
    for name, colr in SHAPE_COLORS.items():
        cv2.putText(img, name, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colr, 2, cv2.LINE_AA)
        y += 22
    return img


def stats(items) -> dict:
    c = {k: 0 for k in SHAPE_COLORS}
    anchors = 0
    for it in items:
        for s in [it["outer"]] + it["holes"]:
            c[s["type"]] += 1
            anchors += {"circle": 4, "ellipse": 4, "rect": 4, "rounded_rect": 8}.get(
                s["type"], len(s.get("points", [])) if s["type"] == "polygon" else len(s.get("beziers", [])))
    c["anchor_points"] = anchors
    return c


def clean_colour_layers(img, masks, pal, mask=None, ignore_background=True):
    """Drop the background colour and the thin anti-aliasing 'edge colour' layers.

    Thin layers (mostly 1-2 px rings around shapes) are re-assigned pixel by pixel to the nearest
    remaining colour, so shape edges land where the colours actually meet."""
    if len(masks) == 0:
        return masks, pal
    H, W = masks.shape[1:]
    labels = np.full((H, W), -1, np.int32)
    for k, m in enumerate(masks):
        labels[m >= 0.5] = k
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    keep = []
    for k, m in enumerate(masks):
        mb = (m >= 0.5).astype(np.uint8)
        opened = cv2.morphologyEx(mb, cv2.MORPH_OPEN, se)
        if mb.sum() > 0 and opened.sum() >= 0.35 * mb.sum():
            keep.append(k)
    if not keep:
        keep = list(range(len(masks)))
    lab = cv2.cvtColor(img[..., :3].astype(np.float32), cv2.COLOR_RGB2LAB)
    centers = np.array([lab[labels == k].mean(0) for k in keep])
    redo = np.isin(labels, [k for k in range(len(masks)) if k not in keep]) | (labels == -1)
    if mask is not None:
        redo &= mask >= 0.5
    if redo.any():
        d = ((lab[redo][:, None, :] - centers[None]) ** 2).sum(-1)
        labels[redo] = np.array(keep)[d.argmin(1)]
    bg = None
    if ignore_background and mask is None:
        border = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
        vals, cnt = np.unique(border[border >= 0], return_counts=True)
        if len(vals) and cnt.max() > 0.5 * border.size:
            bg = int(vals[np.argmax(cnt)])
    new_masks, new_pal = [], []
    for k in keep:
        if k == bg:
            continue
        m = labels == k
        if mask is not None:
            m &= mask >= 0.5
        if m.any():
            new_masks.append(m.astype(np.float32))
            # true colour of the region (median of the original pixels), not the k-means centre
            core = cv2.erode(m.astype(np.uint8), se) > 0
            src = img[..., :3][core] if core.sum() > 20 else img[..., :3][m]
            new_pal.append(np.median(src, axis=0))
    if not new_masks:
        return np.zeros((0, H, W), np.float32), np.zeros((0, 3), np.float32)
    return np.stack(new_masks), np.array(new_pal)


def shape_trace_image(img: np.ndarray, mode: str = "black_and_white", mask: np.ndarray | None = None,
                      threshold: float = 0.5, n_colors: int = 6, method: str = "cutouts", tol: float = 1.5,
                      min_area: float = 30, opts: dict | None = None, width_mm: float = 100.0, seed: int = 0):
    """Full pipeline -> (svg, preview_rgb_u8, types_rgb_u8, stats_text)."""
    H, W = img.shape[:2]
    groups, prev_items = [], []
    if mask is not None and (mask >= 0.5).mean() > 0.999:
        mask = None  # "no background removal" masks cover everything: treat as no mask
    if mode == "black_and_white":
        g = cv2.GaussianBlur(cv.gray_of(img), (0, 0), 1.0)  # stops noise near the threshold breaking shapes up
        if (opts or {}).get("adaptive", False):
            # local threshold for photos / renders with uneven light: ink = darker than its neighbourhood
            # (recesses, engraved lines), or simply very dark (enamel fields)
            sig = max(H, W) * (opts.get("adaptive_size", 0.03))
            local = cv2.GaussianBlur(g, (0, 0), sig)
            ink = (g < local - opts.get("adaptive_offset", 0.04)) | (g < threshold * 0.5)
        else:
            ink = g < threshold
        if mask is not None:
            ink &= mask >= 0.5
        ink = cv.refine_mask(ink.astype(np.float32), 0.5, False, int(min_area), 0) >= 0.5   # drop specks
        # fill only true pinholes: small counters ("0", "8") and panel grids are real holes
        ink = ~(cv.refine_mask((~ink).astype(np.float32), 0.5, False, max(2, int(min_area * 0.08)), 0) >= 0.5)
        items = trace(ink.astype(np.uint8), tol, min_area, opts)
        groups.append(items_to_svg_body(items, "#000000", "black"))
        prev_items.append((items, (0, 0, 0)))
    else:
        _, masks, pal = cv.color_layers(img, n_colors, mask, min_area_px=int(min_area), smooth=2, seed=seed)
        masks, pal = clean_colour_layers(img, masks, pal, mask, ignore_background=(opts or {}).get(
            "ignore_background", True))
        order = list(range(len(masks)))
        if method == "stacked":
            # big areas at the back. A back shape extends under the shapes in front of it (its enclosed
            # holes they cover + a 2 px overlap at shared edges), so no hairline gaps show; holes that
            # reveal the background stay holes.
            order.sort(key=lambda i: -masks[i].sum())
            ms = [masks[i] >= 0.5 for i in order]
            se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            layer_masks = []
            for k in range(len(ms)):
                front = np.zeros_like(ms[0])
                for j in range(k + 1, len(ms)):
                    front |= ms[j]
                mk = ms[k]
                holes = (cv.fill_mask_holes(mk.astype(np.uint8)) > 0) & ~mk
                grown = cv2.dilate(mk.astype(np.uint8), se) > 0
                layer_masks.append(mk | (holes & front) | (grown & front))
            pal = [pal[i] for i in order]
        else:
            layer_masks = [m >= 0.5 for m in masks]
        for k, (m, col) in enumerate(zip(layer_masks, pal)):
            items = trace(m.astype(np.uint8), tol, min_area, opts)
            rgb = tuple(int(v) for v in (np.clip(col, 0, 1) * 255).round())
            hx = "#%02x%02x%02x" % rgb
            groups.append(items_to_svg_body(items, hx, f"colour_{k + 1}_{hx[1:]}"))
            prev_items.append((items, rgb))
    svg = cv._svg_wrap("\n".join(groups), W, H, width_mm)
    prev = np.full((H, W, 3), 255, np.uint8)
    all_items = []
    for items, rgb in prev_items:
        prev = render(items, (H, W), rgb, prev)
        all_items += items
    base = (prev.astype(np.float32) * 0.35 + 255 * 0.65).astype(np.uint8)
    types = render_types(all_items, (H, W), base, thickness=max(2, max(H, W) // 600))
    st = stats(all_items)
    txt = ", ".join(f"{k}: {v}" for k, v in st.items())
    return svg, prev, types, txt
