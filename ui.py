"""On-screen interface (light frosted-glass design): top bar with instrument tabs and the band switch,
a strip of five band cards, an info row and the help sheet. Click targets are rebuilt every frame."""
import time

import theme
from stage import Stage
from theme import ACCENT, INK, MUTED, WHITE, glass, rrect, text, text_size

TOP_Y, BAR_H, STAGE_Y0, MARGIN = 10, 50, 70, 10
INFO_H = 34

HELP = [
    ("INSTRUMENTS", None),
    ("1 to 4, Tab, or click a tab", "guitar, drums, piano, AI plays all"),
    ("K", "AI plays all: change the song key"),
    ("AI BAND", None),
    ("B, or the AI Band switch", "band on or off (five buddies play along)"),
    ("-  /  =", "band tempo down / up by 5 BPM"),
    ("Click a buddy", "mute or unmute that player"),
    ("PLAYING", None),
    ("Guitar", "pinch, drag and release to make a string; swipe to play"),
    ("Poses (trained model)", "peace = power chord, point = octave, fist = mute"),
    ("Open your mouth", "vibrato on whatever you play"),
    ("KEYS", None),
    ("C  /  U  /  S", "clear / undo / change scale (guitar)"),
    ("V  /  F  /  G", "vibrato / face mesh / learned pinch gate"),
    ("H  /  Q", "this help  /  quit"),
]


def stage_height(h):
    return int(h * 0.19)


def play_top(h):
    """Top of the instrument play area: below the top bar, the band cards and the info row."""
    return STAGE_Y0 + stage_height(h) + 8 + INFO_H + 10


class UI:
    def __init__(self, w, h, instruments, band):
        self.w, self.h = w, h
        self.instruments, self.band = instruments, band
        self.stage = Stage(band)
        self.stage_rect = (0, STAGE_Y0, w, STAGE_Y0 + stage_height(h))
        self.rects, self._stage_hits, self._tab_rects = [], [], []
        self.show_help_until = time.perf_counter() + 12.0
        self.help = False

    def hit(self, x, y):
        for x0, y0, x1, y1, action in self._tab_rects + self._stage_hits:
            if x0 <= x <= x1 and y0 <= y <= y1:
                return action
        return None

    def toggle_help(self):
        self.help = not self.help
        self.show_help_until = 0

    # ---- drawn first: the band sits behind everything else ----
    def draw_stage(self, img):
        theme.begin_frame(img)
        self._stage_hits = self.stage.draw(img, self.stage_rect, time.perf_counter())

    # ---- drawn last: always readable ----
    def draw_overlay(self, img, s):
        """s: dict(current, fps, latency, vibrato, gesture_text, hint)"""
        self._tab_rects = []
        y0, y1 = TOP_Y, TOP_Y + BAR_H
        mid = y0 + (BAR_H - 20) // 2 - 2

        # brand
        bw = 196
        glass(img, (MARGIN, y0, MARGIN + bw, y1), r=BAR_H // 2)
        cx, cy = MARGIN + 28, (y0 + y1) // 2
        for i, hgt in enumerate((10, 18, 13)):  # little equaliser logo
            rrect(img, (cx - 11 + i * 8, cy - hgt // 2, cx - 11 + i * 8 + 5, cy + hgt // 2), 2, ACCENT)
        text(img, "Virtual AI Band", (MARGIN + 52, mid), 17, INK, "bold")

        # tabs
        x = MARGIN + bw + 12
        widths = [text_size(inst.title, 15, "semi")[0] + 54 for inst in self.instruments.values()]
        glass(img, (x, y0, x + sum(widths) + 12, y1), r=BAR_H // 2)
        tx = x + 6
        for i, ((name, inst), w) in enumerate(zip(self.instruments.items(), widths)):
            cur = name == s["current"]
            rect = (tx, y0 + 5, tx + w, y1 - 5)
            if cur:
                rrect(img, rect, (BAR_H - 10) // 2, ACCENT)
            text(img, str(i + 1), (tx + 16, y0 + 17), 12, (240, 225, 222) if cur else theme.FAINT, "semi")
            text(img, inst.title, (tx + 32, y0 + 15), 15, WHITE if cur else INK, "semi")
            self._tab_rects.append((*rect, ("instrument", name)))
            tx += w
        x = tx + 12 + 6

        # band switch
        on = self.band.enabled
        sw_w = 148
        glass(img, (x, y0, x + sw_w, y1), r=BAR_H // 2)
        text(img, "AI Band", (x + 18, mid), 15, INK, "semi")
        tr = (x + sw_w - 62, cy - 12, x + sw_w - 16, cy + 12)
        rrect(img, tr, 12, ACCENT if on else (214, 206, 200))
        kx = tr[2] - 14 if on else tr[0] + 14
        theme.circle(img, (kx, cy), 9, WHITE)
        self._tab_rects.append((x, y0, x + sw_w, y1, ("band", None)))

        # status, top right
        lat = s.get("latency")
        pw = 272 if s.get("vibrato") is not None else 150
        px0 = self.w - MARGIN - pw
        glass(img, (px0, y0, self.w - MARGIN, y1), r=BAR_H // 2)
        text(img, f"{s['fps']:.0f} FPS", (px0 + 18, y0 + 8), 13, INK, "semi")
        text(img, lat if lat else "", (px0 + 18, y0 + 26), 11, MUTED, "regular", maxw=120)
        if s.get("vibrato") is not None:
            text(img, "Vibrato", (px0 + 146, y0 + 9), 12, MUTED, "medium")
            theme.meter(img, (px0 + 146, y0 + 30, px0 + pw - 18, y0 + 36), s["vibrato"], ACCENT)

        # info row under the band cards
        iy0 = STAGE_Y0 + stage_height(self.h) + 8
        iy1 = iy0 + INFO_H
        glass(img, (MARGIN, iy0, self.w - MARGIN, iy1), r=INFO_H // 2, alpha=0.7)
        right = self.w - MARGIN - 18
        text(img, "H  help", (right, iy0 + 9), 13, MUTED, "semi", "r")
        right -= text_size("H  help", 13, "semi")[0] + 22
        if self.band.enabled:
            key, bpm = self.band.status()
            e = self.band.cond.energy()
            theme.meter(img, (right - 90, iy0 + 14, right, iy0 + 20), e, theme.GOOD)
            lab = "song energy" if self.band.cond.autopilot else "your energy"
            text(img, lab, (right - 100, iy0 + 9), 12, MUTED, "medium", "r")
            right -= 100 + text_size(lab, 12, "medium")[0] + 20
            text(img, f"{key}   {bpm} BPM", (right, iy0 + 9), 13, INK, "semi", "r")
            right -= text_size(f"{key}   {bpm} BPM", 13, "semi")[0] + 24
        else:
            text(img, "Band off, press B", (right, iy0 + 9), 13, MUTED, "semi", "r")
            right -= text_size("Band off, press B", 13, "semi")[0] + 24
        if s.get("gesture_text"):
            text(img, s["gesture_text"], (right, iy0 + 10), 12, ACCENT, "medium", "r")
            right -= text_size(s["gesture_text"], 12, "medium")[0] + 24
        text(img, s["hint"], (MARGIN + 20, iy0 + 9), 14, INK, "medium", maxw=max(100, right - MARGIN - 40))

        if self.help or time.perf_counter() < self.show_help_until:
            self._help(img)

    def _help(self, img):
        w = 700
        h = 116 + sum(24 if b else 34 for _, b in HELP)
        x0, y0 = (self.w - w) // 2, max(self.h // 2 - h // 2 + 40, STAGE_Y0)
        glass(img, (x0, y0, x0 + w, y0 + h), r=26, alpha=0.9)
        text(img, "Virtual AI Band", (x0 + 32, y0 + 22), 24, INK, "bold")
        text(img, "Play instruments in mid-air and jam with five AI buddies", (x0 + 32, y0 + 56), 13, MUTED, "regular")
        y = y0 + 92
        for a, b in HELP:
            if b is None:
                text(img, a, (x0 + 32, y + 4), 11, ACCENT, "bold")
                y += 34
            else:
                text(img, a, (x0 + 44, y), 14, INK, "semi")
                text(img, b, (x0 + 290, y), 14, MUTED, "regular", maxw=w - 320)
                y += 24
