"""Design system for the on-screen interface: a clean, light "frosted glass" look.

Everything here draws straight onto the OpenCV frame (BGR). Text is rendered with Pillow into small cached
sprites (OpenCV's own fonts look rough), glass panels blur the camera image behind them, and rounded shapes
use cached anti-aliased masks so the per-frame cost stays at a few milliseconds.
"""
import os
from functools import lru_cache

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # the app still runs, just with OpenCV's built-in font
    Image = None

# ---- palette (BGR) -----------------------------------------------------------------------------
INK = (252, 249, 247)       # main text (light, on smoked glass)
MUTED = (208, 200, 194)     # secondary text
FAINT = (160, 152, 146)
WHITE = (255, 255, 255)
GLASS = (44, 38, 34)        # smoked glass tint
ACCENT = (232, 112, 98)     # indigo
ACCENT_SOFT = (252, 236, 234)
GOOD = (170, 210, 80)       # teal
WARN = (60, 160, 235)       # amber
LINE = (104, 96, 90)        # hairlines / meter tracks

FONT_FILES = [  # (path, regular, medium, semibold, bold) collection indices
    ("/System/Library/Fonts/Avenir Next.ttc", 7, 5, 2, 0),
    ("/System/Library/Fonts/HelveticaNeue.ttc", 0, 10, 1, 1),
    ("/System/Library/Fonts/Helvetica.ttc", 0, 0, 1, 1),
    ("/Library/Fonts/Arial Unicode.ttf", 0, 0, 0, 0),
    ("C:/Windows/Fonts/segoeui.ttf", 0, 0, 0, 0),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0, 0, 0, 0),
]
_FONT = None


def _font_spec():
    global _FONT
    if _FONT is None:
        _FONT = False
        if Image is not None:
            for path, *idx in FONT_FILES:
                if os.path.exists(path):
                    _FONT = (path, idx)
                    break
    return _FONT


def mix(c, d, t):
    """Blend colour c toward d by t (0..1)."""
    return tuple(int(c[i] * (1 - t) + d[i] * t) for i in range(3))


def soft(c, t=0.82):
    """A pale tint of colour c."""
    return mix(c, WHITE, t)


def tinted(c, t=0.8):
    """A smoked-glass tint with a hint of colour c (t = how much of the dark base)."""
    return mix(c, GLASS, t)


# ---- text --------------------------------------------------------------------------------------
WEIGHTS = {"regular": 0, "medium": 1, "semi": 2, "bold": 3}


@lru_cache(maxsize=512)
def _sprite(txt, size, color, weight):
    spec = _font_spec()
    if not spec:
        scale = size / 26.0
        (w, h), base = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        a = np.zeros((h + base + 4, w + 4), np.uint8)
        cv2.putText(a, txt, (2, h + 2), cv2.FONT_HERSHEY_SIMPLEX, scale, 255, 1, cv2.LINE_AA)
        return np.array(color, np.uint8), a.astype(np.float32)[..., None] / 255.0
    path, idx = spec
    f = ImageFont.truetype(path, size, index=idx[WEIGHTS[weight]])
    l, t, r, b = f.getbbox(txt)
    img = Image.new("L", (max(1, r - min(l, 0) + 4), max(1, b + int(size * 0.25) + 2)), 0)
    ImageDraw.Draw(img).text((2 - min(l, 0), 0), txt, font=f, fill=255)
    return np.array(color, np.uint8), np.asarray(img, np.float32)[..., None] / 255.0


def text_size(txt, size, weight="regular"):
    _, a = _sprite(txt, size, INK, weight)
    return a.shape[1] - 4, a.shape[0]


def text(img, txt, org, size=16, color=INK, weight="regular", anchor="l", maxw=None):
    """Draw text with its top-left (anchor l), centre (c) or right (r) at org = (x, y_top)."""
    if not txt:
        return 0
    if maxw is not None:
        if text_size(txt, size, weight)[0] > maxw:
            while len(txt) > 1 and text_size(txt + "...", size, weight)[0] > maxw:
                txt = txt[:-1]
            txt = txt.rstrip() + "..."
    col, a = _sprite(txt, size, tuple(int(v) for v in color), weight)
    h, w = a.shape[:2]
    x, y = int(org[0]), int(org[1])
    if anchor == "c":
        x -= (w - 4) // 2
    elif anchor == "r":
        x -= w - 4
    x -= 2
    H, W = img.shape[:2]
    sx0, sy0 = max(0, -x), max(0, -y)
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return w - 4
    roi = img[y0:y1, x0:x1]
    al = a[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)]
    roi[:] = (roi * (1 - al) + col * al).astype(np.uint8)
    return w - 4


# ---- rounded shapes ------------------------------------------------------------------------------
@lru_cache(maxsize=256)
def _mask(w, h, r):
    """Anti-aliased rounded-rectangle coverage (uint8, h x w x 3) and its outline."""
    s = 4
    big = np.zeros((h * s, w * s), np.uint8)
    r = min(r, w // 2, h // 2)
    R = r * s
    cv2.rectangle(big, (R, 0), (w * s - R - 1, h * s - 1), 255, -1)
    cv2.rectangle(big, (0, R), (w * s - 1, h * s - R - 1), 255, -1)
    for cx, cy in ((R, R), (w * s - R - 1, R), (R, h * s - R - 1), (w * s - R - 1, h * s - R - 1)):
        cv2.circle(big, (cx, cy), R, 255, -1)
    m = cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA)
    inner = cv2.erode(m, np.ones((3, 3), np.uint8))
    o = cv2.subtract(m, inner)
    return cv2.merge([m, m, m]), cv2.merge([o, o, o])


def _blend(roi, target, mask):
    """roi = roi * (1 - mask) + target * mask, all uint8, in place."""
    roi[:] = cv2.add(cv2.multiply(roi, cv2.bitwise_not(mask), scale=1 / 255.0), cv2.multiply(target, mask, scale=1 / 255.0))


def _clip(img, x0, y0, x1, y1):
    H, W = img.shape[:2]
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if cx1 <= cx0 or cy1 <= cy0:
        return None
    return cx0, cy0, cx1, cy1, (slice(cy0 - y0, cy1 - y0), slice(cx0 - x0, cx1 - x0))


def _solid(roi, color):
    t = np.empty_like(roi)
    t[:] = color
    return t


def rrect(img, rect, r, color, alpha=1.0, border=None, border_alpha=1.0):
    x0, y0, x1, y1 = (int(v) for v in rect)
    if x1 <= x0 or y1 <= y0:
        return
    c = _clip(img, x0, y0, x1, y1)
    if c is None:
        return
    cx0, cy0, cx1, cy1, sl = c
    m, o = _mask(x1 - x0, y1 - y0, int(r))
    roi = img[cy0:cy1, cx0:cx1]
    if alpha > 0:
        mm = m[sl] if alpha >= 1 else cv2.convertScaleAbs(m[sl], alpha=alpha)
        _blend(roi, _solid(roi, color), mm)
    if border is not None:
        oo = o[sl] if border_alpha >= 1 else cv2.convertScaleAbs(o[sl], alpha=border_alpha)
        _blend(roi, _solid(roi, border), oo)


def circle(img, c, r, color, alpha=1.0, ring=None, ring_w=3):
    """Alpha-blended filled circle with an optional solid ring (anti-aliased)."""
    cx, cy, r = int(c[0]), int(c[1]), int(r)
    pad = ring_w + 2
    x0, y0 = max(0, cx - r - pad), max(0, cy - r - pad)
    x1, y1 = min(img.shape[1], cx + r + pad), min(img.shape[0], cy + r + pad)
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    if alpha > 0:
        ov = roi.copy()
        cv2.circle(ov, (cx - x0, cy - y0), r, color, -1, cv2.LINE_AA)
        cv2.addWeighted(ov, alpha, roi, 1 - alpha, 0, roi)
    if ring is not None:
        cv2.circle(roi, (cx - x0, cy - y0), r, ring, ring_w, cv2.LINE_AA)


# ---- frosted glass -------------------------------------------------------------------------------
class _Backdrop:
    """One blurred copy of the camera frame per frame, shared by every glass panel."""
    frame_id = None
    blur = None


_B = _Backdrop()


def begin_frame(img):
    """Call once per frame, before drawing anything on top of the camera image."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(2, w // 10), max(2, h // 10)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 2.2)
    _B.blur = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def glass(img, rect, r=16, alpha=0.68, tint=GLASS, border=(150, 140, 134), shadow=False):
    x0, y0, x1, y1 = (int(v) for v in rect)
    c = _clip(img, x0, y0, x1, y1)
    if c is None:
        return
    cx0, cy0, cx1, cy1, sl = c
    H, W = img.shape[:2]
    roi = img[cy0:cy1, cx0:cx1]
    back = _B.blur[cy0:cy1, cx0:cx1] if _B.blur is not None and _B.blur.shape[:2] == (H, W) else roi
    base = cv2.addWeighted(back, 1 - alpha, _solid(roi, tint), alpha, 0)
    m, o = _mask(x1 - x0, y1 - y0, int(r))
    _blend(roi, base, m[sl])
    if border is not None:
        _blend(roi, _solid(roi, border), o[sl])


def pill_button(img, rect, label, active=False, size=15, weight="semi"):
    x0, y0, x1, y1 = rect
    h = y1 - y0
    if active:
        rrect(img, rect, h // 2, ACCENT)
        text(img, label, ((x0 + x1) // 2, y0 + (h - size) // 2 - 2), size, WHITE, weight, "c")
    else:
        text(img, label, ((x0 + x1) // 2, y0 + (h - size) // 2 - 2), size, INK, weight, "c")


def meter(img, rect, value, color=ACCENT, track=LINE):
    x0, y0, x1, y1 = rect
    r = (y1 - y0) // 2
    rrect(img, rect, r, track)
    w = int((x1 - x0) * min(max(value, 0.0), 1.0))
    if w >= (y1 - y0):
        rrect(img, (x0, y0, x0 + w, y1), r, color)
    elif w > 2:
        rrect(img, (x0, y0, x0 + (y1 - y0), y1), r, color, alpha=0.5 + 0.5 * w / (y1 - y0))


def keycap(img, label, x, y, size=13):
    """A small rounded key chip, returns its right edge."""
    tw = text_size(label, size, "semi")[0]
    w = tw + 16
    rrect(img, (x, y, x + w, y + size + 10), 6, (70, 62, 58), border=LINE)
    text(img, label, (x + w // 2, y + 4), size, INK, "semi", "c")
    return x + w
