"""The playable instruments: Guitar, Drums, Piano, and the hands-free "AI plays all" mode. Each one owns its on-screen layout,
its hit / pluck logic and its drawing."""
import numpy as np
import cv2

import render
import theme
from gestures import DrawGesture
from pluck import PluckDetector
from theory import chord_name
from strings import StringManager, midi_name, midi_to_freq

TIPS = (4, 8, 12, 16, 20)


class Ctx:
    """Everything an instrument needs from the app. `area` = (x0, y0, x1, y1): the play area below the stage."""

    def __init__(self, audio, band, w, h, top=272, right=0):
        self.audio, self.band, self.w, self.h = audio, band, w, h
        self.area = (0, top, w - right, h)
        self.gate_on = False  # learned pinch gate (guitar)


def _strength(speed, base=0.2, top=2200.0):
    return float(min(1.0, base + (1 - base) * speed / top))


def _overlay(img, draw_fn, alpha):
    ov = img.copy()
    draw_fn(ov)
    cv2.addWeighted(ov, alpha, img, 1 - alpha, 0, img)


def _label(img, txt, org, scale=0.6, color=(255, 255, 255)):
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


# ---- hit zones ---------------------------------------------------------------------------------
class Circle:
    def __init__(self, cx, cy, r): self.cx, self.cy, self.r = cx, cy, r
    def contains(self, p, m=0): return (p[0] - self.cx) ** 2 + (p[1] - self.cy) ** 2 <= (self.r + m) ** 2


class Rect:
    def __init__(self, x0, y0, x1, y1): self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
    def contains(self, p, m=0): return self.x0 - m <= p[0] <= self.x1 + m and self.y0 - m <= p[1] <= self.y1 + m


def seg_point_dist(a, b, c):
    """Distance from point c to segment a-b."""
    ab = b - a
    L2 = float(ab @ ab)
    t = 0.0 if L2 < 1e-9 else min(max(float((c - a) @ ab) / L2, 0.0), 1.0)
    return float(np.linalg.norm(a + t * ab - c))


class ZoneTracker:
    """Point-in-zone tracking with hysteresis, used by the piano (needs enter *and* exit).
    An enter counts as a press only when fast enough and the zone has cooled down."""

    def __init__(self, probes, min_speed, margin=8.0, cooldown=0.07):
        self.probes, self.min_speed, self.margin, self.cooldown = probes, min_speed, margin, cooldown
        self.prev, self.inside, self.last_hit = {}, {}, {}

    def update(self, hands, zones, now):
        enters, exits = [], []  # enters: (zone, strength, hand); exits: (zone, hand, probe)
        for hid, pts in hands.items():
            for p in self.probes:
                key, cur = (hid, p), pts[p]
                prev = self.prev.get(key)
                self.prev[key] = (cur.copy(), now)
                speed = 0.0
                if prev is not None and now - prev[1] < 0.25:
                    speed = float(np.linalg.norm(cur - prev[0])) / max(now - prev[1], 1e-3)
                old = self.inside.get(key)
                if old is not None and zones[old].contains(cur, self.margin):
                    zi = old                                   # hysteresis: stay in the zone you were in
                else:
                    zi = next((i for i, z in enumerate(zones) if z.contains(cur)), None)
                if zi != old:
                    if old is not None:
                        exits.append((old, hid, p))
                    if zi is not None and speed >= self.min_speed and now - self.last_hit.get(zi, -9) >= self.cooldown:
                        self.last_hit[zi] = now
                        enters.append((zi, _strength(speed), hid))
                self.inside[key] = zi
        for key in [k for k in self.inside if k[0] not in hands]:   # hand left the view: release its zones
            if self.inside[key] is not None:
                exits.append((self.inside[key], key[0], key[1]))
            del self.inside[key]; self.prev.pop(key, None)
        return enters, exits


class StrikeTracker:
    """Drum-strike detection. Fixes the classic virtual-drum failures:
      * overshoot / tunnelling - the whole path the fingertip travelled between two frames is tested
        against each pad (not just where it ended up), so hitting the pad and flying past still counts;
      * re-tapping without leaving the pad - a sharp downward velocity onset *inside* a pad is a strike;
      * accidental hits while repositioning - a lateral entry needs high speed, a downward entry needs less.
    """

    def __init__(self, probes=TIPS, enter_speed=80.0, fast_speed=380.0, down_speed=420.0, margin=16.0, cooldown=0.08):
        self.probes, self.enter_speed, self.fast_speed = probes, enter_speed, fast_speed
        self.down_speed, self.margin, self.cooldown = down_speed, margin, cooldown
        self.prev, self.vy, self.last = {}, {}, {}

    def update(self, hands, circles, now):
        """Returns [(pad index, strength, hand id)]."""
        out = []
        for hid, pts in hands.items():
            for p in self.probes:
                key, cur = (hid, p), pts[p]
                prev = self.prev.get(key)
                self.prev[key] = (cur.copy(), now)
                if prev is None or not (1e-3 < now - prev[1] < 0.25):
                    self.vy[key] = 0.0
                    continue
                dt = now - prev[1]
                v = (cur - prev[0]) / dt
                speed, vy = float(np.linalg.norm(v)), float(v[1])
                onset = vy >= self.down_speed and self.vy.get(key, 0.0) < 0.6 * self.down_speed
                self.vy[key] = vy
                for zi, c in enumerate(circles):
                    r = c.r + self.margin
                    ctr = np.array([c.cx, c.cy])
                    in_prev = float(np.linalg.norm(prev[0] - ctr)) <= r
                    in_cur = float(np.linalg.norm(cur - ctr)) <= r
                    hit = False
                    if not in_prev and seg_point_dist(prev[0], cur, ctr) <= r:      # entered, or flew right through
                        hit = speed >= self.fast_speed or (vy >= 0.3 * speed and speed >= self.enter_speed)
                    elif in_prev and in_cur and onset:                              # downward tap inside the pad
                        hit = True
                    if hit and now - self.last.get(zi, -9.0) >= self.cooldown:
                        self.last[zi] = now
                        out.append((zi, _strength(speed), hid))
        for key in [k for k in self.prev if k[0] not in hands]:
            del self.prev[key]; self.vy.pop(key, None)
        return out


class Instrument:
    name = ""
    title = ""
    hint = ""
    fist_mutes = False

    def __init__(self, ctx): self.ctx = ctx
    def update(self, hands, poses, now, t_capture): ...
    def draw(self, img, now): ...
    def clear(self): ...
    def undo(self): ...
    def cycle(self): ...
    def on_enter(self): ...
    def on_exit(self): ...


# ---- guitar ------------------------------------------------------------------------------------
class Guitar(Instrument):
    name, title = "guitar", "Guitar"
    hint = "Pinch thumb + index, drag, release = new string.  Swipe a finger across it to play."
    fist_mutes = True

    def __init__(self, ctx):
        super().__init__(ctx)
        self.mgr, self.plucker, self.gestures = StringManager(ctx.w), PluckDetector(), {}

    @staticmethod
    def voicing(midi, pose):
        """The plucking hand's pose is the playing technique."""
        if pose == "peace":                         # power chord: root + fifth + octave
            return [midi, midi + 7, midi + 12]
        if pose == "point" and midi + 12 <= 96:     # lead: an octave up
            return [midi + 12]
        return [midi]

    def update(self, hands, poses, now, t_capture):
        for hid, pts in hands.items():
            g = self.gestures.setdefault(hid, DrawGesture())
            label, conf = poses.get(hid, ("pinch", 1.0))
            allow = not (self.ctx.gate_on and label != "pinch" and conf >= 0.6)  # only a real pinch starts a string
            done = g.update(pts, allow_start=allow)
            if done:
                self.mgr.add(*done)
        for hid, g in self.gestures.items():
            if hid not in hands:
                g.update(None)
        busy = {hid: g.active for hid, g in self.gestures.items()}  # a pinching hand can't pluck
        for s, strength, hid in self.plucker.update(hands, busy, self.mgr.strings, now):
            pose = poses.get(hid, ("open", 1.0))[0]
            if pose == "fist":
                continue
            self.mgr.pluck(s, strength, now)
            notes = self.voicing(s.midi, pose)
            for m in notes:
                self.ctx.audio.play_sound("guitar", m, strength * (0.85 if len(notes) > 1 else 1.0),
                                          t_capture if m == notes[0] else None)
            self.ctx.band.note_played(s.midi, now)

    def draw(self, img, now):
        for s in self.mgr.strings:
            render.draw_string(img, s, now)
        for g in self.gestures.values():
            if g.pinching:
                render.draw_preview(img, g.p1, g.p2)

    def clear(self): self.mgr.clear()
    def undo(self): self.mgr.undo()
    def cycle(self): self.mgr.cycle_scale()


# ---- drums -------------------------------------------------------------------------------------
class Drums(Instrument):
    name, title = "drums", "Drums"
    hint = "Strike the pads with your fingertips or fists - hit down, overshooting is fine."
    # (name, x fraction, y fraction, radius in px when the play area is 465 px tall, colour BGR)
    LAYOUT = [("crash", .10, .20, 70, (99, 179, 237)), ("hihat", .18, .64, 68, (150, 200, 140)),
              ("tom1", .38, .22, 74, (235, 170, 110)), ("tom2", .54, .22, 74, (230, 130, 140)),
              ("ride", .79, .19, 74, (170, 205, 110)), ("snare", .34, .70, 84, (190, 190, 196)),
              ("floor", .75, .62, 79, (190, 130, 220)), ("kick", .55, .78, 93, (110, 110, 235))]

    def __init__(self, ctx):
        super().__init__(ctx)
        x0, y0, x1, y1 = ctx.area
        k = (y1 - y0) / 465.0
        self.pads = [(n, Circle(x0 + fx * (x1 - x0), y0 + fy * (y1 - y0), r * k), col) for n, fx, fy, r, col in self.LAYOUT]
        self.tracker = StrikeTracker()
        self.flash = {}

    def update(self, hands, poses, now, t_capture):
        for zi, strength, hid in self.tracker.update(hands, [p[1] for p in self.pads], now):
            self.ctx.audio.play_sound("drum", self.pads[zi][0], strength, t_capture)
            self.ctx.band.hit(now)
            self.flash[zi] = now

    def draw(self, img, now):
        for i, (n, c, col) in enumerate(self.pads):
            f = max(0.0, 1 - (now - self.flash.get(i, -9)) / 0.25)
            ctr, r = (c.cx, c.cy), c.r
            theme.circle(img, (ctr[0], ctr[1] + 6), r, (60, 50, 45), alpha=0.10)                 # soft shadow
            theme.circle(img, ctr, r, theme.soft(col, 0.82), alpha=0.58 + 0.3 * f)
            theme.circle(img, ctr, r - 7, theme.soft(col, 0.9), alpha=0.35, ring=None)
            theme.circle(img, ctr, r * (1 + 0.06 * f), col, alpha=0.0, ring=theme.mix(col, theme.INK, 0.12), ring_w=4 if f < 0.3 else 6)
            if f > 0:
                theme.circle(img, ctr, r, col, alpha=0.55 * f)
            theme.text(img, n.upper(), (c.cx, c.cy - 11), 17, theme.mix(col, theme.INK, 0.65), "bold", "c")


# ---- piano -------------------------------------------------------------------------------------
class Piano(Instrument):
    name, title = "piano", "Piano"
    hint = "A full keyboard, C4 to C6. Press keys with your fingertips - hold to sustain, lift to release."
    START_MIDI, N_WHITE = 60, 15   # C4 .. C6
    WHITE_PCS = (0, 2, 4, 5, 7, 9, 11)
    NOTE_LETTERS = {0: "C", 2: "D", 4: "E", 5: "F", 7: "G", 9: "A", 11: "B"}

    def __init__(self, ctx):
        super().__init__(ctx)
        x0, y0, x1, y1 = ctx.area
        ww = (x1 - x0) / self.N_WHITE
        top = y1 - max(200.0, 0.55 * (y1 - y0))
        bot = y1 - 8
        bh = (bot - top) * 0.62
        self.geom = (x0, x1, top, bot)
        whites, blacks = [], []
        for wi in range(self.N_WHITE):
            octave, pc = divmod(wi, 7)
            midi = self.START_MIDI + 12 * octave + self.WHITE_PCS[pc]
            whites.append((midi, Rect(x0 + wi * ww, top, x0 + (wi + 1) * ww, bot)))
            if self.WHITE_PCS[pc] in (0, 2, 5, 7, 9) and wi < self.N_WHITE - 1:
                cx = x0 + (wi + 1) * ww
                blacks.append((midi + 1, Rect(cx - ww * 0.31, top, cx + ww * 0.31, top + bh)))
        self.keys = blacks + whites  # black first: they are on top, so they win the hit test
        self.tracker = ZoneTracker(TIPS, min_speed=30, margin=8, cooldown=0.05)
        self.held = {}

    def update(self, hands, poses, now, t_capture):
        enters, exits = self.tracker.update(hands, [k[1] for k in self.keys], now)
        for zi, strength, hid in enters:
            midi = self.keys[zi][0]
            self.held[zi] = self.held.get(zi, 0) + 1
            self.ctx.audio.play_sound("piano", midi, strength, t_capture, group=f"piano{midi}")
            self.ctx.band.note_played(midi, now)
        for zi, hid, p in exits:
            if zi in self.held:
                self.held[zi] -= 1
                if self.held[zi] <= 0:
                    del self.held[zi]
                    self.ctx.audio.release(f"piano{self.keys[zi][0]}")

    def on_exit(self):
        for zi in list(self.held):
            self.ctx.audio.release(f"piano{self.keys[zi][0]}")
        self.held.clear()
        self.tracker = ZoneTracker(TIPS, min_speed=30, margin=8, cooldown=0.05)

    def draw(self, img, now):
        x0, x1, top, bot = self.geom
        hover = {z for z in self.tracker.inside.values() if z is not None}
        isblack = lambda m: m % 12 in (1, 3, 6, 8, 10)
        theme.glass(img, (int(x0) + 4, int(top) - 18, int(x1) - 4, int(bot) + 8), r=18, alpha=0.8)
        for i, (m, r) in enumerate(self.keys):
            if isblack(m):
                continue
            held, near = i in self.held, i in hover
            col = theme.mix(theme.ACCENT, theme.WHITE, 0.62) if held else (252, 240, 236) if near else theme.WHITE
            theme.rrect(img, (r.x0 + 1, r.y0, r.x1 - 1, r.y1), 7, col, alpha=0.95, border=theme.LINE)
            letter = self.NOTE_LETTERS[m % 12] + (str(m // 12 - 1) if m % 12 == 0 else "")
            theme.text(img, letter, ((r.x0 + r.x1) / 2, r.y1 - 30), 15, theme.ACCENT if held else theme.MUTED, "semi", "c")
        for i, (m, r) in enumerate(self.keys):
            if not isblack(m):
                continue
            col = theme.ACCENT if i in self.held else (96, 86, 82) if i in hover else (62, 54, 50)
            theme.rrect(img, (r.x0, r.y0, r.x1, r.y1), 6, col, alpha=0.96)


# ---- AI plays all ------------------------------------------------------------------------------
class AutoBand(Instrument):
    """Hands-free: you play nothing, the five agents perform a full arrangement (intro -> verse -> chorus)."""
    name, title = "auto", "AI plays all"
    hint = "Sit back: your band plays everything.  [K] change key   [=]/[-] tempo   click a buddy to mute it."

    def on_enter(self): self.ctx.band.set_autopilot(True)
    def on_exit(self): self.ctx.band.set_autopilot(False)
    def cycle(self): self.ctx.band.cycle_key()

    def draw(self, img, now):
        band = self.ctx.band
        x0, y0, x1, y1 = self.ctx.area
        key = band.cond.eff_key
        bar, step = band.position
        n, gap = 4, 14
        w = (x1 - x0 - 2 * 14 - gap * (n - 1)) / n
        yy0, yy1 = int(y1 - 150), int(y1 - 26)
        sec = band.cond.section
        if sec:
            theme.glass(img, (int(x0) + 14, yy0 - 46, int(x0) + 14 + 190, yy0 - 12), r=17, alpha=0.8)
            theme.text(img, "Section", (int(x0) + 30, yy0 - 38), 12, theme.MUTED, "medium")
            theme.text(img, sec.capitalize(), (int(x0) + 90, yy0 - 40), 16, theme.INK, "bold")
        for i in range(n):
            cur = i == bar % n
            r = (int(x0 + 14 + i * (w + gap)), yy0, int(x0 + 14 + i * (w + gap) + w), yy1)
            cx = (r[0] + r[2]) // 2
            if cur:
                theme.rrect(img, (r[0], r[1] + 4, r[2], r[3] + 4), 24, (60, 40, 40), 0.16)
                theme.rrect(img, r, 24, theme.ACCENT, border=(240, 160, 160))
            else:
                theme.glass(img, r, r=24, alpha=0.72)
            theme.text(img, chord_name(key, i), (cx, yy0 + 22), 52 if cur else 40, theme.WHITE if cur else theme.INK, "bold", "c")
            for j in range(4):  # beat dots
                on = cur and step // 4 == j
                theme.circle(img, (cx - 33 + j * 22, yy1 - 22), 6 if on else 4,
                             theme.WHITE if on else ((255, 215, 212) if cur else theme.FAINT))


ORDER = [Guitar, Drums, Piano, AutoBand]
