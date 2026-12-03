"""
CraftLab challenge-coin generator (pure numpy / OpenCV / PIL).

Builds a coin face as a depth map plus the files a MOPA fiber laser needs:
  * patina  - raised design + recessed field that you blacken, then polish the high points
  * enamel  - cloisonne-style recessed colour wells separated by raised metal walls
  * relief  - sculpted 3D centre (from a depth map) inside a lettered ring

Conventions: height 1.0 = untouched coin surface, 0.0 = deepest point.
"""
from __future__ import annotations

import glob
import math
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import craft_cv as cv

HERE = os.path.dirname(os.path.abspath(__file__))

METALS = {
    "brass": (0.84, 0.67, 0.33),
    "gold_plated": (0.96, 0.79, 0.38),
    "nickel_silver": (0.80, 0.81, 0.83),
    "copper": (0.80, 0.47, 0.31),
    "antique_bronze": (0.56, 0.41, 0.24),
    "black_nickel": (0.24, 0.24, 0.26),
    "stainless": (0.72, 0.73, 0.75),
}
STYLES = ["enamel", "patina", "relief"]
RIM_PATTERNS = ["beaded", "plain", "rope"]
SEPARATORS = ["star", "dot", "none"]
ART_MODES = ["auto", "lines", "silhouette_raised", "silhouette_recessed"]


# ---------------------------------------------------------------------------- fonts
def list_fonts() -> dict:
    """label -> (path, variation_name or None). Drop .ttf/.otf files into
    CraftLab/fonts or ComfyUI/models/fonts to add your own."""
    fonts = {}
    fdir = os.path.join(HERE, "fonts")
    builtin = [("Anton (condensed bold)", "Anton-Regular.ttf", None),
               ("Montserrat Black", "Montserrat-Variable.ttf", "Black"),
               ("Montserrat Bold", "Montserrat-Variable.ttf", "Bold"),
               ("Crimson Text Bold (serif)", "CrimsonText-Bold.ttf", None)]
    for label, fn, var in builtin:
        p = os.path.join(fdir, fn)
        if os.path.exists(p):
            fonts[label] = (p, var)
    extra_dirs = [fdir]
    try:
        import folder_paths  # type: ignore
        extra_dirs.append(os.path.join(folder_paths.models_dir, "fonts"))
    except Exception:
        pass
    known = {os.path.basename(v[0]) for v in fonts.values()}
    for d in extra_dirs:
        for p in sorted(glob.glob(os.path.join(d, "*.[ot]tf"))):
            if os.path.basename(p) not in known:
                fonts[os.path.splitext(os.path.basename(p))[0]] = (p, None)
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"]:
        if os.path.exists(p):
            fonts[os.path.splitext(os.path.basename(p))[0]] = (p, None)
    if not fonts:
        fonts["PIL default"] = (None, None)
    return fonts


def load_font(label: str, size_px: int):
    fonts = list_fonts()
    path, var = fonts.get(label, next(iter(fonts.values())))
    if path is None:
        return ImageFont.load_default(size_px)
    f = ImageFont.truetype(path, max(4, int(size_px)))
    if var:
        try:
            f.set_variation_by_name(var)
        except Exception:
            pass
    return f


def font_for_cap_height(label: str, cap_px: float):
    """Pick a pixel size whose capital 'H' is cap_px tall."""
    probe = load_font(label, 200)
    l, t, r, b = probe.getbbox("H", anchor="ls")
    cap200 = max(1, b - t)
    return load_font(label, int(round(200 * cap_px / cap200)))


# ---------------------------------------------------------------------------- text on an arc
def _glyph(font, ch: str, cap_px: float):
    """Render one character so the middle of its cap height sits at the cell centre."""
    l, t, r, b = font.getbbox(ch, anchor="ls")
    pad = int(cap_px) + 4
    w = max(1, int(math.ceil(font.getlength(ch)))) + 2 * pad
    h = int(math.ceil(cap_px)) * 2 + 2 * pad + max(0, int(b))
    img = Image.new("L", (w, h), 0)
    base_y = h / 2 + cap_px / 2
    ImageDraw.Draw(img).text((pad, base_y), ch, font=font, fill=255, anchor="ls")
    # horizontal centre of the advance box
    cx = pad + font.getlength(ch) / 2
    return img, cx, h / 2


def arc_text_mask(size: int, center: float, radius_px: float, text: str, font, cap_px: float,
                  tracking_px: float, position: str, max_span_deg: float = 160.0) -> np.ndarray:
    """Text along a circle. position 'top' reads clockwise over the top, 'bottom' reads
    left-to-right along the bottom (letters upright)."""
    canvas = Image.new("L", (size, size), 0)
    text = text.strip()
    if not text:
        return np.zeros((size, size), np.float32)
    advs = [font.getlength(c) + tracking_px for c in text]
    total = sum(advs) - tracking_px
    span = math.degrees(total / radius_px)
    if span > max_span_deg:  # shrink to fit
        k = max_span_deg / span
        font = font.font_variant(size=max(4, int(font.size * k)))
        cap_px *= k
        tracking_px *= k
        advs = [font.getlength(c) + tracking_px for c in text]
        total = sum(advs) - tracking_px
    sign = 1 if position == "top" else -1
    phi_mid = -90.0 if position == "top" else 90.0
    start = phi_mid - sign * math.degrees(total / radius_px) / 2
    s = 0.0
    for ch, adv in zip(text, advs):
        a = adv - tracking_px
        phi = start + sign * math.degrees((s + a / 2) / radius_px)
        s += adv
        if ch == " ":
            continue
        g, gcx, gcy = _glyph(font, ch, cap_px)
        # glyph 'up' must point outward (top) or inward (bottom)
        delta = phi + 90.0 if position == "top" else phi - 90.0
        # shift so the rotation centre is the glyph's advance centre
        W, H = g.size
        shifted = Image.new("L", (W * 2, H * 2), 0)
        shifted.paste(g, (int(round(W - gcx)), int(round(H - gcy))))
        rot = shifted.rotate(-delta, resample=Image.BICUBIC, expand=False)
        px = center + radius_px * math.cos(math.radians(phi))
        py = center + radius_px * math.sin(math.radians(phi))
        canvas.paste(255, (int(round(px - W)), int(round(py - H))), rot)
    return np.asarray(canvas, np.float32) / 255.0


def separator_mask(size, center, radius_px, cap_px, kind) -> np.ndarray:
    m = np.zeros((size, size), np.uint8)
    if kind == "none":
        return m.astype(np.float32)
    for phi in (0.0, 180.0):
        cx = center + radius_px * math.cos(math.radians(phi))
        cy = center + radius_px * math.sin(math.radians(phi))
        r = cap_px * 0.45
        if kind == "dot":
            cv2.circle(m, (int(round(cx * 4)), int(round(cy * 4))), int(round(r * 0.7 * 4)), 1, -1,
                       lineType=cv2.LINE_AA, shift=2)
        else:
            pts = []
            for k in range(10):
                rr = r if k % 2 == 0 else r * 0.42
                a = math.radians(-90 + k * 36)
                pts.append([cx + rr * math.cos(a), cy + rr * math.sin(a)])
            cv2.fillPoly(m, [np.round(np.array(pts) * 4).astype(np.int32)], 1, lineType=cv2.LINE_AA, shift=2)
    return m.astype(np.float32)


def center_text_mask(size, center, r_px, text, font_label, cap_px) -> np.ndarray:
    """Horizontal multi-line text (e.g. 'PRESENTED TO / NAME') fitted inside the centre circle."""
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    if not lines:
        return np.zeros((size, size), bool)
    fnt = font_for_cap_height(font_label, cap_px)
    gap = cap_px * 0.55
    widths = [fnt.getlength(ln) for ln in lines]
    block_h = len(lines) * cap_px + (len(lines) - 1) * gap
    # scale down until every line fits the circle chord at its height
    k = 1.0
    for _ in range(30):
        ok = True
        for i, w in enumerate(widths):
            y = -block_h * k / 2 + i * (cap_px + gap) * k + cap_px * k / 2
            yy = max(abs(y - cap_px * k / 2), abs(y + cap_px * k / 2))
            chord = 2 * math.sqrt(max((r_px * 0.92) ** 2 - yy ** 2, 0))
            if w * k > chord:
                ok = False
        if ok:
            break
        k *= 0.94
    fnt = font_for_cap_height(font_label, cap_px * k)
    img = Image.new("L", (size, size), 0)
    dr = ImageDraw.Draw(img)
    top = center - block_h * k / 2
    for i, ln in enumerate(lines):
        base = top + i * (cap_px + gap) * k + cap_px * k
        dr.text((center, base), ln, font=fnt, fill=255, anchor="ms")
    return np.asarray(img) >= 128


# ---------------------------------------------------------------------------- art placement
def place_art(size, center, r_px, art=None, mask=None, depth=None, scale=1.0):
    """Fit artwork (cropped to its mask) inside a circle of radius r_px."""
    out_rgb = np.ones((size, size, 3), np.float32)
    out_m = np.zeros((size, size), np.float32)
    out_d = np.zeros((size, size), np.float32)
    if art is None:
        return out_rgb, out_m, out_d
    h, w = art.shape[:2]
    m = np.ones((h, w), np.float32) if mask is None else mask.astype(np.float32)
    if depth is not None and depth.shape[:2] != (h, w):
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
    ys, xs = np.nonzero(m > 0.5)
    if len(xs) == 0:
        return out_rgb, out_m, out_d
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    art, m = art[y0:y1, x0:x1], m[y0:y1, x0:x1]
    depth = depth[y0:y1, x0:x1] if depth is not None else None
    bh, bw = m.shape
    # scale so the crop's half-diagonal fits the circle (scale>1 lets it fill and clip)
    k = (r_px * scale) / (0.5 * math.hypot(bw, bh))
    nw, nh = max(1, int(round(bw * k))), max(1, int(round(bh * k)))
    interp = cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC
    a2 = np.clip(cv2.resize(art, (nw, nh), interpolation=interp), 0, 1)
    m2 = np.clip(cv2.resize(m, (nw, nh), interpolation=cv2.INTER_LINEAR), 0, 1)
    d2 = cv2.resize(depth, (nw, nh), interpolation=cv2.INTER_LINEAR) if depth is not None else None
    ox, oy = int(round(center - nw / 2)), int(round(center - nh / 2))
    # paste with clipping
    sx0, sy0 = max(0, -ox), max(0, -oy)
    dx0, dy0 = max(0, ox), max(0, oy)
    cw, ch = min(nw - sx0, size - dx0), min(nh - sy0, size - dy0)
    if cw <= 0 or ch <= 0:
        return out_rgb, out_m, out_d
    out_rgb[dy0:dy0 + ch, dx0:dx0 + cw] = a2[sy0:sy0 + ch, sx0:sx0 + cw]
    out_m[dy0:dy0 + ch, dx0:dx0 + cw] = m2[sy0:sy0 + ch, sx0:sx0 + cw]
    if d2 is not None:
        out_d[dy0:dy0 + ch, dx0:dx0 + cw] = d2[sy0:sy0 + ch, sx0:sx0 + cw]
    return out_rgb, out_m, out_d


def _erode(mask: np.ndarray, r_px: float) -> np.ndarray:
    if r_px < 0.5:
        return mask
    d = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    return (d > r_px).astype(np.uint8)


def _hex(rgb) -> str:
    r, g, b = (np.clip(np.asarray(rgb), 0, 1) * 255).round().astype(int)
    return f"#{r:02x}{g:02x}{b:02x}"


def _parse_hex(s: str):
    s = s.strip().lstrip("#")
    try:
        return tuple(int(s[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    except Exception:
        return (0.10, 0.20, 0.45)


# ---------------------------------------------------------------------------- the coin
def build_coin(art=None, art_mask=None, relief_depth=None, *, diameter_mm=44.45, px_per_mm=25.0,
               style="enamel", rim_mm=2.0, rim_pattern="beaded", band_mm=6.0, ring_mm=0.6,
               top_text="", bottom_text="", font="Anton (condensed bold)", text_mm=3.2, tracking_mm=0.35,
               text_style="raised", separator="star", art_scale=1.0, art_mode="auto", ink_threshold=0.5,
               field_depth_mm=0.30, well_depth_mm=0.35, relief_depth_mm=0.60, wall_mm=0.30,
               enamel_colors=4, darkest_is_metal=True, field_color="#1d3557", min_well_mm2=1.0,
               center_text="", center_text_mm=3.5, seed=0) -> dict:
    ppm = float(px_per_mm)
    S = int(round(diameter_mm * ppm)) | 1  # odd so there is a true centre pixel
    c = (S - 1) / 2.0
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    rr = np.hypot(xx - c, yy - c) / ppm  # mm from centre
    theta = np.arctan2(yy - c, xx - c)
    R = diameter_mm / 2.0
    disc = rr <= R
    r_bo = R - rim_mm
    has_band = band_mm > 0 and (top_text.strip() or bottom_text.strip() or band_mm > 0)
    r_bi = r_bo - band_mm if band_mm > 0 else r_bo
    r_c = r_bi - ring_mm
    if r_c <= 1:
        raise ValueError("rim + band + ring leave no room for the centre artwork")

    rim = disc & (rr > r_bo)
    band = (rr <= r_bo) & (rr > r_bi) if band_mm > 0 else np.zeros_like(disc)
    ring = (rr <= r_bi) & (rr > r_c)
    centre = rr <= r_c

    # --- rim pattern (part of the rim becomes a recessed track with raised detail)
    rim_recess = np.zeros_like(disc)
    if rim_pattern != "plain" and rim_mm >= 1.0:
        tw = min(rim_mm * 0.55, 1.4)
        track = (rr > r_bo) & (rr <= r_bo + tw)
        if rim_pattern == "beaded":
            rb = tw * 0.36  # bead radius
            rmid = r_bo + tw / 2
            n = max(12, int(2 * math.pi * rmid / (rb * 2.8)))
            ang = (theta % (2 * math.pi)) / (2 * math.pi) * n
            frac = (ang - np.floor(ang) - 0.5) * (2 * math.pi * rmid / n)  # mm along arc from bead centre
            bead = np.hypot(frac, rr - rmid) <= rb
            rim_recess = track & ~bead
        else:  # rope: slanted raised strands
            n = max(24, int(2 * math.pi * (r_bo + tw / 2) / (tw * 0.9)))
            ph = (theta / (2 * math.pi) * n + (rr - r_bo) / tw * 0.8) % 1.0
            rim_recess = track & (ph > 0.62)

    # --- lettering
    text_m = np.zeros((S, S), np.float32)
    if band_mm > 0:
        cap_px = min(text_mm, band_mm * 0.78) * ppm
        fnt = font_for_cap_height(font, cap_px)
        r_txt = (r_bi + r_bo) / 2 * ppm
        trk = tracking_mm * ppm
        text_m = np.maximum(text_m, arc_text_mask(S, c, r_txt, top_text, fnt, cap_px, trk, "top"))
        text_m = np.maximum(text_m, arc_text_mask(S, c, r_txt, bottom_text, fnt, cap_px, trk, "bottom"))
        text_m = np.maximum(text_m, separator_mask(S, c, r_txt, cap_px, separator))
        text_m = text_m * band
    text_b = text_m >= 0.5

    # --- artwork
    a_rgb, a_m, a_d = place_art(S, c, r_c * ppm, art, art_mask, relief_depth, art_scale)
    a_m = a_m * centre
    subj = a_m >= 0.5
    ctext = center_text_mask(S, c, r_c * ppm, center_text, font, center_text_mm * ppm) & centre

    depth = np.zeros((S, S), np.float32)  # mm below surface
    wells = np.full((S, S), -1, np.int32)
    well_colors: list = []
    patina = np.zeros((S, S), bool)

    def band_field():
        return band & ~text_b if text_style == "raised" else band & text_b

    if style in ("patina", "relief"):
        fd = field_depth_mm
        depth[band_field()] = fd
        depth[rim_recess] = fd
        if style == "patina":
            mode = art_mode
            if mode == "auto":
                # line art (lots of white inside the subject) -> engrave the lines; solid shapes -> raise them
                ink_frac = (cv.gray_of(a_rgb)[subj] < ink_threshold).mean() if subj.any() else 0
                mode = "lines" if ink_frac < 0.55 else "silhouette_raised"
            if mode == "lines":
                ink = subj & (cv.gray_of(a_rgb) < ink_threshold)
                depth[ink] = fd
            elif mode == "silhouette_raised":
                depth[centre & ~subj] = fd
                ink = subj & (cv.gray_of(a_rgb) < ink_threshold)
                # keep interior line detail as shallow engraved lines on the raised shape
                depth[ink & (_erode(subj, 0.4 * ppm) > 0)] = fd * 0.5
            else:  # silhouette_recessed
                depth[subj] = fd
            if ctext.any():
                depth[centre & ~subj & ~ctext] = fd
            patina = depth > 0
        else:  # relief
            rd = relief_depth_mm
            if a_d.any() and subj.any():
                d = a_d.copy()
                lo, hi = np.percentile(d[subj], [2, 98])
                d = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
            else:  # fallback: luminance as height
                d = cv2.GaussianBlur(cv.gray_of(a_rgb), (0, 0), 1.0 * ppm / 10)
            d = cv2.GaussianBlur(d, (0, 0), max(0.5, 0.08 * ppm))
            h = rd * (1.0 - d)  # closest = surface
            depth[centre] = rd
            depth[subj] = h[subj]
            depth[ctext] = 0.0
            patina = depth > rd * 0.6
    else:  # enamel
        wd = well_depth_mm
        wall_r = wall_mm * ppm / 2
        regions = []  # (mask, rgb)
        if subj.any():
            n = int(enamel_colors) + (1 if darkest_is_metal else 0)
            _, masks, pal = cv.color_layers(a_rgb, n, subj.astype(np.float32), min_area_px=int(0.3 * ppm * ppm),
                                            smooth=2, seed=seed)
            order = list(range(len(masks)))
            if darkest_is_metal and len(order) > 1:
                lum = [cv.gray_of(np.asarray(p)[None, None])[0, 0] for p in pal]
                metal_idx = int(np.argmin(lum))
                order.remove(metal_idx)
            for i in order:
                regions.append((masks[i] >= 0.5, pal[i]))
        fc = _parse_hex(field_color)
        regions.append((centre & ~subj & ~ctext, fc))   # centre background (centre text stays metal)
        regions.append((band_field(), fc))      # lettering band
        min_px = min_well_mm2 * ppm * ppm
        for m, col in regions:
            m = _erode(m & ~ring & ~rim, wall_r).astype(bool)
            if m.sum() < min_px:
                continue
            # split into connected wells so each can be filled separately, drop specks
            n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
            keep = np.zeros(n_cc, bool)
            keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_px
            m = keep[cc]
            if not m.any():
                continue
            # one colour index per distinct colour
            hx = _hex(col)
            idx = next((k for k, cc_ in enumerate(well_colors) if _hex(cc_) == hx), None)
            if idx is None:
                well_colors.append(tuple(float(x) for x in col))
                idx = len(well_colors) - 1
            wells[m] = idx
        depth[wells >= 0] = wd
        depth[rim_recess] = wd  # bead track gets antiqued / or fill with field colour
        patina = rim_recess.copy()

    depth[~disc] = 0
    max_d = float(depth.max()) if depth.max() > 0 else 1.0
    return {
        "depth_mm": depth, "max_depth_mm": max_d, "disc": disc, "wells": wells,
        "well_colors": well_colors, "patina": patina & disc, "px_per_mm": ppm, "diameter_mm": diameter_mm,
        "style": style, "size": S,
    }


# ---------------------------------------------------------------------------- outputs
def depth_image(coin: dict, black_is_deep: bool = True) -> np.ndarray:
    """Grayscale engrave map: white = untouched surface (and outside the coin)."""
    d = coin["depth_mm"] / max(coin["max_depth_mm"], 1e-6)
    g = 1.0 - d
    if not black_is_deep:
        g = np.where(coin["disc"], 1.0 - g, 1.0)
    return np.where(coin["disc"], g, 1.0).astype(np.float32)


def render_preview(coin: dict, metal: str = "brass", patina_strength: float = 0.85,
                   exaggerate: float = 5.0) -> np.ndarray:
    ppm = coin["px_per_mm"]
    S = coin["size"]
    hmm = -coin["depth_mm"] * exaggerate
    hmm = cv2.GaussianBlur(hmm, (0, 0), 0.6)
    gy, gx = np.gradient(hmm)
    gx, gy = gx * ppm, gy * ppm
    n = np.dstack([-gx, -gy, np.ones_like(gx)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    L = np.array([-0.55, -0.65, 1.0]); L /= np.linalg.norm(L)
    Hh = L + np.array([0, 0, 1.0]); Hh /= np.linalg.norm(Hh)
    diff = np.clip((n * L).sum(2), 0, 1)
    spec = np.clip((n * Hh).sum(2), 0, 1) ** 60
    base = np.array(METALS[metal], np.float32)
    # brushed-metal radial sheen
    c = (S - 1) / 2
    yy, xx = np.mgrid[0:S, 0:S]
    sheen = 0.06 * np.cos(np.arctan2(yy - c, xx - c) * 2 + 0.6)
    col = base[None, None] * (0.38 + 0.62 * diff[..., None] + sheen[..., None]) + 0.55 * spec[..., None]
    if coin["style"] == "relief":
        ao = coin["depth_mm"] / max(coin["max_depth_mm"], 1e-6)
        col *= (1 - 0.35 * ao)[..., None]
    pat = coin["patina"]
    if pat.any():
        dark = np.array([0.07, 0.06, 0.05])[None, None] * (0.6 + 0.6 * diff[..., None])
        a = (patina_strength * cv2.GaussianBlur(pat.astype(np.float32), (0, 0), 0.7))[..., None]
        col = col * (1 - a) + dark * a
    wells = coin["wells"]
    for i, wc in enumerate(coin["well_colors"]):
        m = wells == i
        if m.any():
            gloss = 0.88 + 0.12 * np.clip(1 - (yy + xx) / (2 * S), 0, 1)
            enamel = np.array(wc)[None, None] * gloss[..., None] + 0.06
            col[m] = enamel[m]
    col = np.clip(col, 0, 1)
    # bevel + antialiased edge on white
    R = coin["diameter_mm"] / 2 * ppm
    dist = np.hypot(yy - c, xx - c)
    edge = np.clip((R - dist) / (0.5 * ppm), 0, 1)
    col *= (0.7 + 0.3 * edge)[..., None]
    alpha = np.clip(R - dist + 0.5, 0, 1)[..., None]
    return (col * alpha + (1 - alpha)).astype(np.float32)


def enamel_guide(coin: dict) -> tuple[np.ndarray, str]:
    """Flat colour-by-number map for filling the wells."""
    S = coin["size"]
    img = np.ones((S, S, 3), np.float32)
    img[coin["disc"]] = 0.82
    img[coin["patina"]] = 0.25
    lines = []
    for i, wc in enumerate(coin["well_colors"]):
        m = coin["wells"] == i
        if not m.any():
            continue
        img[m] = wc
        area = m.sum() / coin["px_per_mm"] ** 2
        lines.append(f"{i + 1}: {_hex(wc)} ({area:.0f} mm2)")
    u8 = cv.to_u8(img)
    scale = max(0.4, S / 1400)
    for i in range(len(coin["well_colors"])):
        m = (coin["wells"] == i).astype(np.uint8)
        n, cc, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
        for j in range(1, n):
            if stats[j, cv2.CC_STAT_AREA] < (2.5 * coin["px_per_mm"]) ** 2:
                continue
            # put the label at the most interior point of the well
            comp = (cc == j).astype(np.uint8)
            dt = cv2.distanceTransform(comp, cv2.DIST_L2, 3)
            y, x = np.unravel_index(dt.argmax(), dt.shape)
            lum = cv.gray_of(np.asarray(coin["well_colors"][i])[None, None])[0, 0]
            fg = (0, 0, 0) if lum > 0.5 else (255, 255, 255)
            txt = str(i + 1)
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, int(2 * scale)))
            cv2.putText(u8, txt, (int(x - tw / 2), int(y + th / 2)), cv2.FONT_HERSHEY_SIMPLEX, scale, fg,
                        max(1, int(2 * scale)), cv2.LINE_AA)
    return cv.to_f32(u8), "\n".join(lines) if lines else "(no enamel wells)"


def coin_svg(coin: dict, levels: int = 0) -> str:
    """Layered SVG at true size: one fill group per depth step (+ enamel colour groups for reference).

    Engrave each depth group with the same settings, deepest group last; the stack builds the depth.
    """
    ppm = coin["px_per_mm"]
    S = coin["size"]
    D = coin["diameter_mm"]
    d = coin["depth_mm"]
    groups = []
    c = (S - 1) / 2
    groups.append(f'<g id="outline_reference" fill="none" stroke="#0000ff" stroke-width="{0.05 * ppm:.2f}">'
                  f'<circle cx="{c:.2f}" cy="{c:.2f}" r="{D / 2 * ppm:.2f}"/></g>')
    vals = np.unique(np.round(d[d > 0], 3))
    if levels and levels > 0 and len(vals) > levels:
        steps = np.linspace(coin["max_depth_mm"] / levels, coin["max_depth_mm"], levels)
    else:
        steps = vals
    prev = 0.0
    for k, s in enumerate(steps):
        thr = (prev + s) / 2 if k else s * 0.5
        m = (d >= thr - 1e-6).astype(np.uint8)
        pd = cv._contours_to_path(m, 0.5, smooth=False)
        g = int(220 - 180 * (k + 1) / max(len(steps), 1))
        if pd:
            groups.append(f'<g id="engrave_step{k + 1}_to_{s:.2f}mm"><path d="{pd}" fill="rgb({g},{g},{g})" '
                          f'fill-rule="evenodd"/></g>')
        prev = s
    for i, wc in enumerate(coin["well_colors"]):
        m = (coin["wells"] == i).astype(np.uint8)
        pd = cv._contours_to_path(m, 0.5, smooth=False)
        if pd:
            groups.append(f'<g id="enamel_{i + 1}_{_hex(wc)[1:]}" style="display:none"><path d="{pd}" '
                          f'fill="{_hex(wc)}" fill-rule="evenodd"/></g>')
    return cv._svg_wrap("\n".join(groups), S, S, D)


# ---------------------------------------------------------------------------- jig + batch
def _hole_with_notch(cx, cy, R, rn, direction_deg=90.0, n=180):
    """Polygon of a circle (radius R) unioned with a finger notch circle (radius rn) on its edge."""
    u = np.array([math.cos(math.radians(direction_deg)), math.sin(math.radians(direction_deg))])
    v = np.array([-u[1], u[0]])
    if rn <= 0:
        a = np.linspace(0, 2 * math.pi, n, endpoint=False)
        return [(cx + R * math.cos(t), cy + R * math.sin(t)) for t in a]
    x = (2 * R * R - rn * rn) / (2 * R)
    y = math.sqrt(max(R * R - x * x, 0))
    a1 = math.atan2(y, x)
    pts = []
    for t in np.linspace(a1, 2 * math.pi - a1, n):
        p = R * (math.cos(t) * u + math.sin(t) * v)
        pts.append((cx + p[0], cy + p[1]))
    b_a = math.atan2(-y, x - R)
    b_b = math.atan2(y, x - R)
    for t in np.linspace(b_a, b_b, max(12, n // 4))[1:-1]:
        p = R * u + rn * (math.cos(t) * u + math.sin(t) * v)
        pts.append((cx + p[0], cy + p[1]))
    return pts


def build_jig(diameter_mm: float, sheet_w_mm=200.0, sheet_h_mm=200.0, margin_mm=8.0, gap_mm=5.0,
              clearance_mm=0.25, notch_mm=10.0, label: str = ""):
    """Coin-holding jig for the diode laser: cut this from plywood that is about as thick as the
    coin, glue it to a solid base of the same size. Returns (svg, centres_mm)."""
    hole = diameter_mm + clearance_mm
    pitch = hole + gap_mm + (notch_mm * 0.5 if notch_mm else 0)
    usable_w = sheet_w_mm - 2 * margin_mm
    usable_h = sheet_h_mm - 2 * margin_mm - 6.0  # leave a strip for the label
    cols = max(1, int((usable_w - hole) // pitch) + 1)
    rows = max(1, int((usable_h - hole - notch_mm * 0.5) // pitch) + 1)
    grid_w = (cols - 1) * pitch + hole
    grid_h = (rows - 1) * pitch + hole
    x0 = (sheet_w_mm - grid_w) / 2 + hole / 2
    y0 = margin_mm + 6.0 + (usable_h - grid_h) / 2 + hole / 2
    centres = [(round(x0 + i * pitch, 3), round(y0 + j * pitch, 3)) for j in range(rows) for i in range(cols)]
    cut = [f'<rect x="0" y="0" width="{sheet_w_mm:.3f}" height="{sheet_h_mm:.3f}"/>']
    for (cx, cy) in centres:
        pts = _hole_with_notch(cx, cy, hole / 2, notch_mm / 2, 90.0)
        cut.append('<path d="M' + " L".join(f"{x:.3f},{y:.3f}" for x, y in pts) + ' Z"/>')
    score = []
    for k, (cx, cy) in enumerate(centres):
        score.append(f'<text x="{cx - hole / 2:.2f}" y="{cy - hole / 2 - 0.8:.2f}" font-size="3" '
                     f'font-family="Arial">{k + 1}</text>')
    # origin marker + label (engrave/score)
    score.append(f'<path d="M2,2 L12,2 M2,2 L2,12" fill="none" stroke="#0000ff" stroke-width="0.3"/>')
    txt = label or f"coin jig  D{diameter_mm:g} mm  {cols}x{rows}  origin = top-left"
    score.append(f'<text x="14" y="6.5" font-size="3.5" font-family="Arial">{txt}</text>')
    svg = (f'<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" '
           f'width="{sheet_w_mm}mm" height="{sheet_h_mm}mm" viewBox="0 0 {sheet_w_mm} {sheet_h_mm}">\n'
           f'<g id="cut" fill="none" stroke="#ff0000" stroke-width="0.1">{"".join(cut)}</g>\n'
           f'<g id="engrave_labels" fill="#0000ff" stroke="none">{"".join(score)}</g>\n</svg>\n')
    return svg, centres


def batch_layout(coin_img: np.ndarray, px_per_mm: float, centres, sheet_w_mm=200.0, sheet_h_mm=200.0):
    """Tile one coin image at every jig position on a sheet-sized white canvas (same px/mm)."""
    W, H = int(round(sheet_w_mm * px_per_mm)), int(round(sheet_h_mm * px_per_mm))
    canvas = np.ones((H, W) + coin_img.shape[2:], np.float32)
    s = coin_img.shape[0]
    for cx, cy in centres:
        x = int(round(cx * px_per_mm - (s - 1) / 2))
        y = int(round(cy * px_per_mm - (s - 1) / 2))
        xa, ya = max(0, x), max(0, y)
        xb, yb = min(W, x + s), min(H, y + s)
        if xb > xa and yb > ya:
            canvas[ya:yb, xa:xb] = np.minimum(canvas[ya:yb, xa:xb], coin_img[ya - y:yb - y, xa - x:xb - x])
    return canvas


def jig_preview(diameter_mm, centres, sheet_w_mm, sheet_h_mm, notch_mm, clearance_mm, ppm=4.0):
    W, H = int(sheet_w_mm * ppm), int(sheet_h_mm * ppm)
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (219, 189, 140)
    for k, (cx, cy) in enumerate(centres):
        pts = np.array(_hole_with_notch(cx, cy, (diameter_mm + clearance_mm) / 2, notch_mm / 2)) * ppm
        cv2.fillPoly(img, [np.round(pts * 4).astype(np.int32)], (64, 51, 38), cv2.LINE_AA, shift=2)
        cv2.putText(img, str(k + 1), (int((cx - diameter_mm / 2) * ppm), int((cy - diameter_mm / 2) * ppm) - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4 * ppm / 4 + 0.2, (25, 25, 150), 1, cv2.LINE_AA)
    cv2.line(img, (8, 8), (int(12 * ppm), 8), (25, 25, 150), 2)
    cv2.line(img, (8, 8), (8, int(12 * ppm)), (25, 25, 150), 2)
    return cv.to_f32(img)


def save_png_dpi(img: np.ndarray, path: str, px_per_mm: float, sixteen_bit: bool = False):
    """Save with DPI metadata so laser software imports at true size."""
    dpi = px_per_mm * 25.4
    if img.ndim == 3:
        g = cv.gray_of(img) if np.allclose(img[..., 0], img[..., 1]) else None
        if g is None:
            Image.fromarray(cv.to_u8(img)).save(path, dpi=(dpi, dpi))
            return
        img = g
    if sixteen_bit:
        Image.fromarray((np.clip(img, 0, 1) * 65535 + 0.5).astype(np.uint16)).save(path, dpi=(dpi, dpi))
    else:
        Image.fromarray(cv.to_u8(img), mode="L").save(path, dpi=(dpi, dpi))
