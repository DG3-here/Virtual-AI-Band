"""On-screen interface: instrument tabs, the 3D band stage, hint strip, help. Click targets are rebuilt every frame."""
import time

import cv2

from stage import Stage

ACCENT = (90, 230, 90)
WHITE, GREY = (255, 255, 255), (190, 190, 190)
BAR_H, STAGE_Y0 = 48, 52


def stage_height(h):
    return int(h * 0.20)


def play_top(h):
    """Top of the instrument play area: below the tab bar, the stage and the hint strip."""
    return STAGE_Y0 + stage_height(h) + 26


def _t(img, txt, org, scale=0.6, color=WHITE, thick=2):
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _panel(img, x0, y0, x1, y1, alpha=0.7, color=(22, 22, 22)):
    ov = img.copy()
    cv2.rectangle(ov, (x0, y0), (x1, y1), color, -1)
    cv2.addWeighted(ov, alpha, img, 1 - alpha, 0, img)


HELP = [
    ("INSTRUMENTS", None),
    ("1-4, Tab, or click a tab", "guitar / drums / piano / AI plays all"),
    ("K", "AI plays all: change the song key"),
    ("AI BAND", None),
    ("B  or click the button", "band on / off - 5 robot musicians play along"),
    ("- / =", "band tempo -5 / +5 BPM"),
    ("click a robot", "mute / unmute that player"),
    ("PLAYING", None),
    ("Guitar", "pinch + drag + release = string; swipe = play"),
    ("Poses (needs trained model)", "peace = power chord, point = octave, fist = mute"),
    ("Open your mouth", "vibrato on whatever you play"),
    ("KEYS", None),
    ("C / U / S", "clear / undo / change scale (guitar)"),
    ("V / F / G", "vibrato / face mesh / learned pinch gate"),
    ("H  /  Q", "this help  /  quit"),
]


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

    # ---- drawn first: the band sits "behind" everything else ----
    def draw_stage(self, img):
        now = time.perf_counter()
        self._stage_hits = self.stage.draw(img, self.stage_rect, now)
        x0, y0, x1, y1 = self.stage_rect
        key, bpm = self.band.status()
        e = self.band.cond.energy()
        head = "AI BAND" + (f"   {key}  |  {bpm} BPM" if self.band.enabled else "   off - press B")
        _t(img, head, (12, y0 + 17), 0.5, ACCENT if self.band.enabled else GREY, 1)
        if self.band.enabled:
            _t(img, "song energy" if self.band.cond.autopilot else "your energy", (x1 - 250, y0 + 17), 0.42, GREY, 1)
            cv2.rectangle(img, (x1 - 160, y0 + 7), (x1 - 12, y0 + 18), (70, 70, 70), -1)
            cv2.rectangle(img, (x1 - 160, y0 + 7), (x1 - 160 + int(148 * e), y0 + 18), (60, 170, 255), -1)

    # ---- drawn last: always readable ----
    def draw_overlay(self, img, s):
        """s: dict(current, fps, latency, vibrato, gesture_text, hint)"""
        self._tab_rects = []
        x = 8
        for i, (name, inst) in enumerate(self.instruments.items()):
            w, cur = 50 + 12 * len(inst.title), name == s["current"]
            _panel(img, x, 6, x + w, BAR_H - 4, 0.88 if cur else 0.6, ACCENT if cur else (30, 30, 30))
            _t(img, f"{i + 1}  {inst.title}", (x + 12, 34), 0.68, (0, 0, 0) if cur else WHITE, 2)
            self._tab_rects.append((x, 6, x + w, BAR_H - 4, ("instrument", name)))
            x += w + 6
        on = self.band.enabled
        _panel(img, x + 6, 6, x + 206, BAR_H - 4, 0.88, (60, 60, 255) if on else (45, 45, 45))
        _t(img, f"AI BAND {'ON' if on else 'OFF'}", (x + 22, 34), 0.68, WHITE, 2)
        self._tab_rects.append((x + 6, 6, x + 206, BAR_H - 4, ("band", None)))
        # status, top right
        lat = s.get("latency")
        _t(img, f"{s['fps']:.0f} FPS" + (f"  |  {lat}" if lat else ""), (self.w - 290, 22), 0.46, GREY, 1)
        if s.get("vibrato") is not None:
            _t(img, "vibrato", (self.w - 290, 40), 0.4, GREY, 1)
            cv2.rectangle(img, (self.w - 228, 31), (self.w - 12, 41), (70, 70, 70), -1)
            cv2.rectangle(img, (self.w - 228, 31), (self.w - 228 + int(216 * s["vibrato"]), 41), (60, 170, 255), -1)
        # hint strip under the stage
        y = STAGE_Y0 + stage_height(self.h)
        _panel(img, 0, y + 2, self.w, y + 24, 0.6)
        _t(img, s["hint"], (12, y + 19), 0.55, WHITE, 1)
        if s.get("gesture_text"):
            _t(img, s["gesture_text"], (self.w - 330, y + 19), 0.45, (255, 220, 120), 1)
        _t(img, "[H] help", (self.w - 90, y + 19), 0.45, GREY, 1)
        if self.help or time.perf_counter() < self.show_help_until:
            self._help(img)

    def _help(self, img):
        w, h = 640, 40 + 28 * len(HELP)
        x0, y0 = (self.w - w) // 2, self.h // 2 - h // 2 + 60
        _panel(img, x0, y0, x0 + w, y0 + h, 0.85)
        _t(img, "AI VIRTUAL ORCHESTRA", (x0 + 18, y0 + 30), 0.8, ACCENT, 2)
        y = y0 + 62
        for a, b in HELP:
            if b is None:
                _t(img, a, (x0 + 18, y), 0.5, (120, 220, 255), 1)
            else:
                _t(img, a, (x0 + 30, y), 0.5, WHITE, 1)
                _t(img, b, (x0 + 270, y), 0.5, GREY, 1)
            y += 24 if b else 28
