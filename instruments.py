"""The playable instruments: Guitar, Drums, Piano, and the hands-free "AI plays all" mode. Each one owns its on-screen layout,
its hit / pluck logic and its drawing."""
import numpy as np
import cv2

import render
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
    LAYOUT = [("crash", .10, .20, 70, (60, 200, 255)), ("hihat", .18, .64, 68, (80, 230, 230)),
              ("tom1", .38, .22, 74, (255, 150, 60)), ("tom2", .54, .22, 74, (255, 110, 110)),
              ("ride", .79, .19, 74, (80, 220, 160)), ("snare", .34, .70, 84, (240, 240, 240)),
              ("floor", .75, .62, 79, (200, 120, 255)), ("kick", .55, .78, 93, (70, 70, 255))]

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
        def shapes(ov):
            for i, (n, c, col) in enumerate(self.pads):
                f = max(0.0, 1 - (now - self.flash.get(i, -9)) / 0.25)
                cv2.circle(ov, (int(c.cx), int(c.cy)), int(c.r), col, -1, cv2.LINE_AA)
                if f > 0:
                    cv2.circle(ov, (int(c.cx), int(c.cy)), int(c.r * (1 + 0.15 * (1 - f))), (255, 255, 255), -1, cv2.LINE_AA)
        _overlay(img, shapes, 0.30)
        for n, c, col in self.pads:
            cv2.circle(img, (int(c.cx), int(c.cy)), int(c.r), col, 3, cv2.LINE_AA)
            _label(img, n.upper(), (int(c.cx) - 7 * len(n) - 2, int(c.cy) + 6), 0.55)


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
        whites = [(i, k) for i, k in enumerate(self.keys) if not isblack(k[0])]
        blacks = [(i, k) for i, k in enumerate(self.keys) if isblack(k[0])]
        def body(ov):
            cv2.rectangle(ov, (int(x0), int(top) - 16), (int(x1), int(bot) + 8), (20, 20, 24), -1)   # fallboard / backing
            for i, (m, r) in whites:
                col = (255, 200, 90) if i in self.held else (255, 235, 200) if i in hover else (248, 248, 248)
                cv2.rectangle(ov, (int(r.x0) + 1, int(r.y0)), (int(r.x1) - 1, int(r.y1)), col, -1)
            for i, (m, r) in blacks:
                col = (255, 150, 30) if i in self.held else (90, 80, 70) if i in hover else (28, 28, 30)
                cv2.rectangle(ov, (int(r.x0), int(r.y0)), (int(r.x1), int(r.y1)), col, -1)
        _overlay(img, body, 0.86)
        for i, (m, r) in whites:
            cv2.rectangle(img, (int(r.x0), int(r.y0)), (int(r.x1), int(r.y1)), (70, 70, 70), 1, cv2.LINE_AA)
            letter = self.NOTE_LETTERS[m % 12] + (str(m // 12 - 1) if m % 12 == 0 else "")
            cv2.putText(img, letter, (int(r.x0 + r.x1) // 2 - 7 * len(letter), int(r.y1) - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (255, 110, 20) if i in self.held else (90, 90, 90), 2, cv2.LINE_AA)
        for i, (m, r) in blacks:
            cv2.rectangle(img, (int(r.x0), int(r.y0)), (int(r.x1), int(r.y1)), (0, 0, 0), 1, cv2.LINE_AA)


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
        w = (x1 - x0) / 4
        yy0, yy1 = int(y1 - 120), int(y1 - 24)
        ov = img.copy()
        for i in range(4):
            cur = i == bar % 4
            r = (int(x0 + i * w + 8), yy0, int(x0 + (i + 1) * w - 8), yy1)
            cv2.rectangle(ov, r[:2], r[2:], (255, 150, 70) if cur else (35, 35, 35), -1)
        cv2.addWeighted(ov, 0.72, img, 0.28, 0, img)
        for i in range(4):
            cur = i == bar % 4
            cx = int(x0 + (i + 0.5) * w)
            name = chord_name(key, i)
            sz = 1.5 if cur else 1.1
            tw = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, sz, 3)[0][0]
            cv2.putText(img, name, (cx - tw // 2, yy0 + 52), cv2.FONT_HERSHEY_SIMPLEX, sz, (255, 255, 255) if cur else (170, 170, 170), 3, cv2.LINE_AA)
            for j in range(4):  # beat dots
                on = cur and step // 4 == j
                cv2.circle(img, (cx - 33 + j * 22, yy1 - 14), 6 if on else 4, (255, 255, 255) if on else (110, 110, 110), -1, cv2.LINE_AA)


ORDER = [Guitar, Drums, Piano, AutoBand]
