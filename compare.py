"""Side-by-side comparison sheet for A/B-testing redraw models (or any set of images)."""
from __future__ import annotations

import math

import cv2
import numpy as np


def grey_fraction(img: np.ndarray) -> float:
    """Share of pixels that are neither near-black nor near-white: how far a 'black & white' redraw is from
    really being two-tone. Lower is cleaner for laser line art."""
    g = img[..., :3].mean(2)
    return float(((g > 0.15) & (g < 0.85)).mean())


def compact_stats(text: str) -> str:
    """'circle: 3, ellipse: 0, ..., anchor_points: 812' -> 'circle 3 | bezier 40 | anchors 812' (zeros dropped)."""
    parts = []
    for kv in str(text or "").split(","):
        if ":" not in kv:
            return str(text or "")
        k, v = (s.strip() for s in kv.split(":", 1))
        if v in ("0", "0.0"):
            continue
        parts.append(f"{k.replace('anchor_points', 'anchors').replace('_', ' ')} {v}")
    parts.sort(key=lambda p: not p.startswith("anchors"))  # the number that matters most goes first
    return " | ".join(parts)


def _first_lines(text: str, n: int = 2, width: int = 46) -> list:
    """Up to n lines of at most ~width chars, wrapping at ' | ' separators (then at spaces)."""
    text = compact_stats(text)
    out = []
    for line in text.splitlines():
        cur = ""
        for tok in line.strip().split(" | "):
            cand = f"{cur} | {tok}" if cur else tok
            if len(cand) <= width or not cur:
                cur = cand[:width]
            else:
                out.append(cur)
                cur = tok[:width]
            if len(out) >= n:
                return out
        if cur:
            out.append(cur)
        if len(out) >= n:
            break
    return out[:n]


def _fit(img: np.ndarray, box_w: int, box_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    k = min(box_w / w, box_h / h)
    return cv2.resize(img[..., :3].astype(np.float32), (max(1, int(w * k)), max(1, int(h * k))),
                      interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)


def compare_sheet(images: list, labels: list, notes: list, cell: int = 512, columns: int = 3,
                  show_grey: bool = True) -> np.ndarray:
    """images: list of HxWx3 float arrays or None (a muted / missing lane). One labelled cell per slot."""
    n = len(images)
    cols = max(1, min(columns, n))
    rows = int(math.ceil(n / cols))
    head, foot = 44, 80
    ch = cell + head + foot
    sheet = np.full((rows * ch, cols * cell, 3), 0.93, np.float32)
    u8 = (sheet * 255).astype(np.uint8)
    for i in range(n):
        r, c = divmod(i, cols)
        x0, y0 = c * cell, r * ch
        cv2.rectangle(u8, (x0 + 4, y0 + head - 2), (x0 + cell - 5, y0 + head + cell - 6), (200, 200, 200), 1)
        lab = labels[i] if i < len(labels) else f"#{i + 1}"
        cv2.putText(u8, lab[:34], (x0 + 10, y0 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (30, 30, 30), 2, cv2.LINE_AA)
        img = images[i]
        lines = []
        if img is None:
            cv2.putText(u8, "not run (lane muted or no input)", (x0 + 40, y0 + head + cell // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 120, 120), 1, cv2.LINE_AA)
        else:
            sm = _fit(np.clip(img, 0, 1), cell - 12, cell - 12)
            yy = y0 + head + (cell - 8 - sm.shape[0]) // 2
            xx = x0 + (cell - sm.shape[1]) // 2
            u8[yy:yy + sm.shape[0], xx:xx + sm.shape[1]] = (sm * 255).astype(np.uint8)
            if show_grey:
                lines.append(f"grey pixels: {grey_fraction(img) * 100:.1f}%  ({img.shape[1]}x{img.shape[0]})")
        lines += _first_lines(notes[i] if i < len(notes) else "", 3 - len(lines), width=52)
        for k, t in enumerate(lines[:3]):
            cv2.putText(u8, t, (x0 + 10, y0 + head + cell + 18 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (70, 70, 70), 1, cv2.LINE_AA)
    return u8.astype(np.float32) / 255
