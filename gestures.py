"""Pinch detection (with hysteresis) and the draw-a-string state machine."""
import numpy as np

THUMB_TIP, INDEX_TIP, MIDDLE_MCP, WRIST = 4, 8, 9, 0
PINCH_ON, PINCH_OFF = 0.25, 0.40  # ratio of pinch distance to hand size


def pinch_ratio(pts):
    size = np.linalg.norm(pts[WRIST] - pts[MIDDLE_MCP]) + 1e-6
    return float(np.linalg.norm(pts[THUMB_TIP] - pts[INDEX_TIP]) / size)


def pinch_point(pts):
    return (pts[THUMB_TIP] + pts[INDEX_TIP]) / 2


class DrawGesture:
    """One per hand. Pinch = anchor p1, drag, release = place p2."""

    def __init__(self):
        self.pinching = False
        self.p1 = None
        self.p2 = None
        self.cooldown = 0  # frames since release during which this hand can't pluck
        self._close_frames = 0

    def update(self, pts, allow_start=True):
        """pts: (21,2) or None. Returns (p1, p2) when a string was released, else None.
        allow_start=False blocks *starting* a new string (used by the learned-pose gate)."""
        if pts is None:
            self.pinching = False
            self.p1 = None
            return None
        r = pinch_ratio(pts)
        if self.cooldown > 0:
            self.cooldown -= 1
        done = None
        self._close_frames = self._close_frames + 1 if (r < PINCH_ON and (allow_start or self.pinching)) else 0
        if not self.pinching and self._close_frames >= 2:  # must hold pinch 2 frames: ignores swipe blips
            self.pinching = True
            self.p1 = pinch_point(pts).copy()
            self.p2 = self.p1.copy()
        elif self.pinching and r > PINCH_OFF:
            self.pinching = False
            done = (self.p1, pinch_point(pts).copy())
            self.p1 = None
            self.cooldown = 4
        elif self.pinching:
            self.p2 = pinch_point(pts).copy()
        return done

    @property
    def active(self):
        return self.pinching or self.cooldown > 0
