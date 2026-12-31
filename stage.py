"""The band's stage: five cute 3D musician buddies drawn with a tiny software 3D engine
(rotation, perspective, face shading, painter's-algorithm depth sorting, two-bone arm IK).
Each buddy animates from what its agent is really playing: arms strike on every note, the head nods,
the mouth opens, the whole body bounces to the beat and the instrument flashes the drum that was just hit."""
import math

import cv2

import theme
import numpy as np

AA = cv2.LINE_AA
LIGHT = np.array([-0.45, 0.75, 0.55]); LIGHT /= np.linalg.norm(LIGHT)
CAM_D = 9.0          # camera distance in model units (perspective strength)
DARK, SKIN = (74, 68, 64), (240, 240, 240)  # BGR
PEACH = (190, 214, 252)
GOLD, WOOD = (70, 190, 235), (45, 90, 150)
EYE, MOUTH = (60, 40, 70), (60, 50, 170)
# visual left-to-right order on stage; the drummer sits in the middle
ROLE_TEXT = {"Guitarist": "Guitar", "Keys": "Piano", "Drummer": "Drums", "Bassist": "Bass", "Soloist": "Lead"}
STAGE_ORDER = ["Guitarist", "Keys", "Drummer", "Bassist", "Soloist"]


def shade(col, lam):
    return tuple(int(max(0, min(255, c * lam))) for c in col)


def two_bone(shoulder, hand, l1, l2, pole):
    """Analytic 2-bone IK: returns (elbow, reachable hand). `pole` says which way the elbow points."""
    shoulder, hand = np.asarray(shoulder, float), np.asarray(hand, float)
    d = hand - shoulder
    dist = float(np.linalg.norm(d)) + 1e-9
    dist = min(dist, (l1 + l2) * 0.999)
    u = d / (np.linalg.norm(d) + 1e-9)
    a = (l1 * l1 - l2 * l2 + dist * dist) / (2 * dist)
    h = math.sqrt(max(l1 * l1 - a * a, 0.0))
    p = np.asarray(pole, float)
    p = p - u * float(p @ u)
    p = p / (np.linalg.norm(p) + 1e-9)
    return shoulder + u * a + p * h, shoulder + u * dist


class Scene:
    """One figure's 3D view. Add primitives, then flush() to paint them far-to-near."""

    def __init__(self, img, cx, floor_y, sc, yaw, pitch=0.28):
        cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        self.R, self.img, self.cx, self.fy, self.sc = Rx @ Ry, img, cx, floor_y, sc
        self.items = []

    def tp(self, P):
        q = self.R @ np.asarray(P, float)
        k = CAM_D / (CAM_D - q[2])
        return np.array([self.cx + q[0] * k * self.sc, self.fy - q[1] * k * self.sc]), q[2], k

    def _add(self, z, fn):
        self.items.append((z, len(self.items), fn))

    def flush(self):
        for _, _, fn in sorted(self.items):
            fn()
        self.items = []

    # ---- primitives ----
    def sphere(self, P, r, col, bias=0.0, spec=True):
        p, z, k = self.tp(P)
        R, c, img = max(1, int(r * self.sc * k)), (int(p[0]), int(p[1])), self.img
        def draw():
            o = max(1, int(R * 0.2))
            cv2.circle(img, c, R + 1, shade(col, 0.32), -1, AA)                              # toon outline
            cv2.circle(img, c, R, shade(col, 0.62), -1, AA)
            cv2.circle(img, (c[0] - o, c[1] - o), max(1, int(R * 0.84)), shade(col, 0.9), -1, AA)
            cv2.circle(img, (c[0] - 2 * o, c[1] - 2 * o), max(1, int(R * 0.45)), shade(col, 1.12), -1, AA)
            if spec and R > 6:
                cv2.circle(img, (c[0] - int(R * 0.42), c[1] - int(R * 0.45)), max(1, int(R * 0.12)), (255, 255, 255), -1, AA)
        self._add(z + bias, draw)

    def capsule(self, A, B, r, col, bias=0.0):
        pa, za, ka = self.tp(A); pb, zb, kb = self.tp(B)
        th = max(2, int(2 * r * self.sc * (ka + kb) / 2))
        a, b, img = (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), self.img
        def draw():
            for t, lam, off in ((th + 2, 0.32, 0), (th, 0.66, 0), (int(th * 0.72), 0.92, -th * 0.1), (max(1, int(th * 0.28)), 1.15, -th * 0.2)):
                o = int(off)
                for q in (a, b):
                    cv2.circle(img, (q[0] + o, q[1] + o), max(1, t // 2), shade(col, lam), -1, AA)
                cv2.line(img, (a[0] + o, a[1] + o), (b[0] + o, b[1] + o), shade(col, lam), t, AA)
        self._add((za + zb) / 2 + bias, draw)

    _FACES = [((1, 5, 7, 3), (0, 0, 1)), ((0, 4, 6, 2), (0, 0, -1)), ((4, 5, 7, 6), (1, 0, 0)),
              ((0, 1, 3, 2), (-1, 0, 0)), ((2, 3, 7, 6), (0, 1, 0)), ((0, 1, 5, 4), (0, -1, 0))]

    def box(self, C, size, col, rotz=0.0, bias=0.0, outline=True):
        sx, sy, sz = (s / 2 for s in size)
        cz, sz_ = math.cos(rotz), math.sin(rotz)
        Rl = np.array([[cz, -sz_, 0], [sz_, cz, 0], [0, 0, 1]])
        verts = [np.asarray(C, float) + Rl @ np.array([x * sx, y * sy, z * sz]) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
        proj = [self.tp(v) for v in verts]
        zs = float(np.mean([p[1] for p in proj]))
        polys = []
        for idx, n in self._FACES:
            nc = self.R @ (Rl @ np.array(n, float))
            if nc[2] > 0:
                lam = 0.45 + 0.6 * max(0.0, float(nc @ LIGHT))
                polys.append((np.array([proj[i][0] for i in idx], np.int32), lam))
        img = self.img
        def draw():
            for pts, lam in polys:
                cv2.fillConvexPoly(img, pts, shade(col, lam), AA)
                if outline:
                    cv2.polylines(img, [pts], True, shade(col, 0.32), 1, AA)
        self._add(zs + bias, draw)

    def disc(self, C, r, col, normal=(0, 1, 0), flash=0.0, bias=0.0, rim=None):
        p, z, k = self.tp(C)
        nz = abs(float((self.R @ np.array(normal, float))[2]))
        a = max(2, int(r * self.sc * k)); b = max(2, int(a * max(0.2, nz)))
        c, img = (int(p[0]), int(p[1])), self.img
        def draw():
            base = tuple(int(v + (255 - v) * flash) for v in col)
            cv2.ellipse(img, c, (a, b), 0, 0, 360, shade(base, 0.8), -1, AA)
            cv2.ellipse(img, c, (int(a * 0.7), max(1, int(b * 0.7))), 0, 0, 360, shade(base, 1.05), -1, AA)
            cv2.ellipse(img, c, (a, b), 0, 0, 360, shade(rim or col, 0.4), 1, AA)
        self._add(z + bias, draw)

    def drum(self, C, r, h, col, flash=0.0, skin=SKIN):
        C = np.asarray(C, float)
        top, zt, kt = self.tp(C + [0, h / 2, 0]); bot, zb, kb = self.tp(C - [0, h / 2, 0])
        a = max(2, int(r * self.sc * kt)); ab = max(2, int(r * self.sc * kb))
        nz = abs(float((self.R @ np.array([0, 1.0, 0]))[2]))
        bt, bb = max(2, int(a * nz)), max(2, int(ab * nz))
        t, b, img = (int(top[0]), int(top[1])), (int(bot[0]), int(bot[1])), self.img
        def draw():
            cv2.ellipse(img, b, (ab, bb), 0, 0, 360, shade(col, 0.5), -1, AA)
            cv2.fillConvexPoly(img, np.array([(t[0] - a, t[1]), (t[0] + a, t[1]), (b[0] + ab, b[1]), (b[0] - ab, b[1])], np.int32), shade(col, 0.85), AA)
            sk = tuple(int(v + (255 - v) * flash) for v in skin)
            cv2.ellipse(img, t, (a, bt), 0, 0, 360, shade(sk, 0.92), -1, AA)
            cv2.ellipse(img, t, (a, bt), 0, 0, 360, shade(col, 0.6), 2, AA)
        self._add(zt, draw)

    def kick(self, C, r, col, flash=0.0):
        p, z, k = self.tp(C)
        R, c, img = max(3, int(r * self.sc * k)), (int(p[0]), int(p[1])), self.img
        def draw():
            cv2.circle(img, (c[0] + R // 8, c[1] - R // 8), R, shade(col, 0.45), -1, AA)
            sk = tuple(int(v + (255 - v) * flash) for v in SKIN)
            cv2.circle(img, c, R, shade(sk, 0.95), -1, AA)
            cv2.circle(img, c, R, shade(col, 0.9), max(2, R // 8), AA)
            cv2.circle(img, c, max(2, R // 3), shade(col, 0.7), 2, AA)
        self._add(z, draw)

    def music_note(self, pos, size, color, double=False):
        """A floating eighth note drawn in screen space at a 3-D position (always faces the camera)."""
        p, z, k = self.tp(pos)
        u = self.sc * k * size
        img = self.img
        ink = tuple(int(v * 0.72) for v in color)
        def draw():
            x, y = int(p[0]), int(p[1])
            for dx in ((0, int(0.9 * u)) if double else (0,)):
                cv2.ellipse(img, (x + dx, y), (max(2, int(0.28 * u)), max(2, int(0.2 * u))), -25, 0, 360, ink, -1, AA)
                cv2.line(img, (x + dx + int(0.26 * u), y - 1), (x + dx + int(0.26 * u), y - int(1.0 * u)), ink, max(1, int(0.07 * u)), AA)
            top = (x + int(0.26 * u), y - int(1.0 * u))
            end = (x + int(0.26 * u) + (int(0.9 * u) if double else 0), y - int(1.0 * u) + (0 if double else 0))
            if double:
                cv2.line(img, top, end, ink, max(2, int(0.16 * u)), AA)
            else:
                cv2.line(img, top, (top[0] + int(0.35 * u), top[1] + int(0.4 * u)), ink, max(1, int(0.07 * u)), AA)
            cv2.circle(img, (x + int(0.26 * u) - int(0.05 * u), y), 0, color, -1)
        self._add(z + 3.0, draw)

    def face(self, head_c, r, accent, blink, pulse, mood):
        """Cute face painted on the front of the head: glossy eyes with sparkles, blush, mouth."""
        p, z, k = self.tp(head_c)
        nz = max(0.62, abs(float((self.R @ np.array([0, 0, 1.0]))[2])))
        unit = self.sc * k
        pt = lambda x, y, zz: self.tp(np.asarray(head_c, float) + np.array([x, y, zz]) * r)[0]
        eyes = [pt(-0.45, -0.04, 0.9), pt(0.45, -0.04, 0.9)]
        mouth, cheeks = pt(0, -0.5, 0.9), [pt(-0.74, -0.32, 0.65), pt(0.74, -0.32, 0.65)]
        img = self.img
        def draw():
            for c in cheeks:
                cv2.circle(img, (int(c[0]), int(c[1])), max(2, int(0.19 * r * unit)), (178, 160, 250), -1, AA)
                cv2.circle(img, (int(c[0]), int(c[1])), max(1, int(0.12 * r * unit)), (196, 188, 255), -1, AA)
            rx, ry = 0.28 * r * unit * nz, 0.37 * r * unit
            for e in eyes:
                c = (int(e[0]), int(e[1]))
                if blink or mood in ("muted",):
                    cv2.ellipse(img, c, (int(rx), max(2, int(ry * 0.35))), 0, 200, 340, EYE, max(2, int(rx * 0.3)), AA)   # closed: happy arc
                    continue
                cv2.ellipse(img, c, (int(rx), int(ry)), 0, 0, 360, EYE, -1, AA)
                cv2.ellipse(img, (c[0], c[1] + int(ry * 0.22)), (int(rx * 0.78), int(ry * 0.6)), 0, 0, 360, shade(accent, 0.95), -1, AA)
                cv2.ellipse(img, (c[0], c[1] + int(ry * 0.22)), (int(rx * 0.42), int(ry * 0.34)), 0, 0, 360, EYE, -1, AA)
                cv2.circle(img, (c[0] - int(rx * 0.35), c[1] - int(ry * 0.38)), max(1, int(rx * 0.45)), (255, 255, 255), -1, AA)
                cv2.circle(img, (c[0] + int(rx * 0.42), c[1] + int(ry * 0.45)), max(1, int(rx * 0.17)), (255, 255, 255), -1, AA)
            m = (int(mouth[0]), int(mouth[1]))
            mw, mh = max(3, int(0.2 * r * unit * nz)), max(2, int(0.14 * r * unit))
            if mood == "muted":
                cv2.line(img, (m[0] - mw // 2, m[1]), (m[0] + mw // 2, m[1]), MOUTH, 2, AA)
            elif pulse > 0.25:   # singing / playing: open mouth with a little tongue
                oh = max(2, int(mh * (0.55 + 0.9 * pulse)))
                cv2.ellipse(img, m, (int(mw * 0.8), oh), 0, 0, 360, MOUTH, -1, AA)
                cv2.ellipse(img, (m[0], m[1] + oh // 2), (int(mw * 0.5), max(1, oh // 2)), 0, 0, 360, (140, 130, 245), -1, AA)
            else:
                cv2.ellipse(img, m, (mw, mh), 0, 10, 170, MOUTH, 2, AA)
        self._add(z + r + 0.05, draw)


# ---- the buddy ----------------------------------------------------------------------------------
def _pos(v): return np.array(v, float)


def draw_buddy(sc, role, accent, t, beat, pulse, alt, hits, last_key, mood, phase):
    """Build one cute chibi musician (and its instrument). Animation inputs: beat 0..1 (position in the bar),
    pulse 1 -> 0 after each note, alt = hit parity (left/right arm), hits = note count."""
    on = mood == "on"
    bounce = (0.07 * abs(math.sin(math.pi * beat * 4)) if on else 0.015 * math.sin(t * 2 + phase)) + 0.03 * pulse
    sway = 0.07 * math.sin(2 * math.pi * beat * 2) if on else 0.03 * math.sin(t * 1.3 + phase)
    nod = 0.12 * pulse
    blink = ((t + phase * 3) % 3.6) < 0.13
    L, R = 0, 1
    shoulder = [_pos((-0.5, 1.5 + bounce, 0)), _pos((0.5, 1.5 + bounce, 0))]
    rest = [_pos((-0.75, 0.95 + bounce, 0.35)), _pos((0.75, 0.95 + bounce, 0.35))]
    target, stick = [rest[0].copy(), rest[1].copy()], 0.0

    def swing(side, base, depth):  # a strike: the active arm dips by `depth` while the pulse decays
        return base - _pos((0, depth * pulse, 0)) if alt == side else base

    # ---- instrument ----
    if role == "Drummer":
        f = lambda n: pulse if last_key == n else 0.0
        sc.kick((0, 0.55, 0.85), 0.55, accent, f("kick"))
        sc.disc((-1.3, 1.3, 0.5), 0.36, GOLD, flash=f("hihat")); sc.capsule((-1.3, 0.0, 0.5), (-1.3, 1.25, 0.5), 0.04, DARK)
        sc.disc((-1.45, 2.2, 0.15), 0.44, GOLD, normal=(0.3, 1, 0), flash=f("crash")); sc.capsule((-1.45, 0, 0.15), (-1.45, 2.15, 0.15), 0.04, DARK)
        sc.disc((1.5, 2.0, 0.25), 0.48, GOLD, normal=(-0.3, 1, 0), flash=f("ride")); sc.capsule((1.5, 0, 0.25), (1.5, 1.95, 0.25), 0.04, DARK)
        sc.drum((-0.8, 0.95, 1.0), 0.36, 0.2, accent, f("snare"))
        sc.drum((-0.3, 1.22, 0.95), 0.3, 0.24, accent, f("tom1"))
        sc.drum((0.3, 1.22, 0.95), 0.3, 0.24, accent, f("tom2"))
        sc.drum((0.92, 0.8, 1.0), 0.38, 0.42, accent, f("floor"))
        target[L] = swing(0, _pos((-0.55, 1.5, 0.95)), 0.35) + _pos((-0.15 if last_key in ("snare", "hihat", "crash") else 0.2, 0, 0))
        target[R] = swing(1, _pos((0.55, 1.5, 0.95)), 0.35) + _pos((0.2 if last_key in ("tom2", "floor", "ride") else -0.15, 0, 0))
        stick = 0.75
    elif role in ("Bassist", "Guitarist"):
        bass = role == "Bassist"
        body = _pos((0.28, 0.95 + bounce, 0.7)); tilt = 0.5
        sc.box(body, (0.8 if bass else 0.72, 0.9 if bass else 0.8, 0.2), WOOD if bass else accent, rotz=-tilt, bias=0.4)
        neck_end = body + _pos((-1.55 if bass else -1.2, 0.95 if bass else 0.75, 0.0))
        sc.capsule(body + _pos((-0.25, 0.18, 0.05)), neck_end, 0.06, DARK, bias=0.4)
        sc.box(neck_end + _pos((-0.1, 0.07, 0)), (0.18, 0.28, 0.12), DARK, bias=0.4)
        slide = 0.3 * math.sin(hits * 0.9)
        target[L] = _pos((-0.7 + slide * (1 if bass else 0.6), 1.7 + 0.1 * slide + bounce, 0.8))
        up = (hits % 2 == 0)
        target[R] = body + _pos((0.0, (0.25 if up else -0.1) * (pulse + 0.2), 0.25))
    elif role == "Keys":
        sc.box((0, 0.95, 1.0), (2.1, 0.14, 0.75), (235, 235, 235), bias=0.3)
        for i in range(-4, 5):
            if i % 3 != 0:
                sc.box((i * 0.22 - 0.11 * (i % 3 == 1), 1.04, 0.84), (0.1, 0.05, 0.38), DARK, bias=0.35, outline=False)
        sc.capsule((-0.95, 0, 0.95), (-0.95, 0.9, 0.95), 0.045, DARK); sc.capsule((0.95, 0, 0.95), (0.95, 0.9, 0.95), 0.045, DARK)
        sx = 0.3 * math.sin(hits * 1.3)
        target[L] = swing(0, _pos((-0.5 + sx, 1.2 + bounce, 1.0)), 0.14)
        target[R] = swing(1, _pos((0.5 + sx, 1.2 + bounce, 1.0)), 0.14)
    else:  # Soloist: vibraphone
        for i in range(-3, 4):
            sc.box((i * 0.28, 1.05 + 0.04 * i, 1.0), (0.22, 0.06, 0.7 - 0.05 * (i + 3)), accent if i % 2 else shade(accent, 0.8), bias=0.3)
        sc.box((0, 0.9, 1.0), (2.2, 0.06, 0.1), DARK, bias=0.25)
        sc.capsule((-1.0, 0, 0.95), (-1.0, 0.9, 0.95), 0.045, DARK); sc.capsule((1.0, 0, 0.95), (1.0, 0.9, 0.95), 0.045, DARK)
        sx = 0.45 * math.sin(hits * 0.8)
        target[L] = swing(0, _pos((-0.45 + sx, 1.45 + bounce, 1.0)), 0.4)
        target[R] = swing(1, _pos((0.45 + sx, 1.45 + bounce, 1.0)), 0.4)
        stick = 0.6

    # ---- body: stubby legs, round tummy ----
    for s in (-1, 1):
        sc.capsule((s * 0.3, 0.85, 0), (s * 0.32, 0.3, 0.04), 0.2, shade(accent, 0.55))
        sc.sphere((s * 0.32, 0.22, 0.2), 0.3, DARK, spec=False)
    sc.capsule((0, 0.95 + bounce, 0), (0, 1.5 + bounce, 0), 0.55, accent)
    sc.sphere((0, 1.2 + bounce, 0.5), 0.2, shade(accent, 1.35), bias=0.1, spec=False)             # tummy patch
    K = 1.2                                                                                       # big chibi head
    hc = _pos((sway, 2.5 + 0.2 + bounce - nod, 0))                                                # head centre
    sc.sphere(hc, 0.98 * K, PEACH)
    sc.face(hc, 0.98 * K, accent, blink, pulse, mood)
    if mood == "on" and pulse > 0.05:                                                              # floating notes
        rise = 1.0 - pulse
        sc.music_note(hc + _pos((1.4 * K + 0.2 * math.sin(hits), 0.4 + 1.1 * rise, 0.3)), 0.5 * (0.6 + 0.4 * pulse), accent, double=hits % 3 == 0)
    for s in (-1, 1):                                                                              # ear cups
        sc.sphere(hc + _pos((s * 1.0 * K, 0.0, 0.0)), 0.3 * K, accent, bias=-0.2)
    if role == "Drummer":                                                                          # headband
        pts = [hc + _pos((1.0 * K * math.sin(a), 0.4 * K, 1.0 * K * math.cos(a))) for a in np.linspace(-1.15, 1.15, 7)]
        for p, q in zip(pts[:-1], pts[1:]):
            sc.capsule(p, q, 0.08, accent, bias=0.55)
    elif role == "Guitarist":                                                                      # spiky rocker hair
        for dx, dy, rr in ((-0.4, 0.95, 0.24), (0.0, 1.08, 0.28), (0.4, 0.95, 0.24)):
            sc.sphere(hc + _pos((dx * K, dy * K, 0.05)), rr * K, (40, 100, 235), bias=-0.1)
    elif role == "Bassist":                                                                        # beanie with pom-pom
        sc.sphere(hc + _pos((0, 0.9 * K, 0.0)), 0.62 * K, shade(accent, 0.8), bias=0.6, spec=False)
        sc.sphere(hc + _pos((0, 1.36 * K, 0.0)), 0.17 * K, (255, 255, 255), bias=0.6)
    elif role == "Keys":                                                                           # bow
        for dx in (-0.3, 0.3):
            sc.sphere(hc + _pos((dx * K, 1.0 * K, 0.15)), 0.24 * K, (190, 140, 255), bias=0.05)
        sc.sphere(hc + _pos((0, 1.0 * K, 0.2)), 0.14 * K, (130, 90, 230), bias=0.08)
    else:                                                                                          # Soloist: little crown
        for dx, dy in ((-0.42, 0.92), (0.0, 1.06), (0.42, 0.92)):
            sc.sphere(hc + _pos((dx * K, dy * K, 0.05)), 0.17 * K, GOLD)
    for s in (L, R):
        elbow, hand = two_bone(shoulder[s], target[s], 0.7, 0.7, (0.4 * (-1 if s == L else 1), -1.0, -0.2))
        sc.capsule(shoulder[s], elbow, 0.18, accent, bias=0.2)
        sc.capsule(elbow, hand, 0.15, PEACH, bias=0.7)
        sc.sphere(hand, 0.22, PEACH, bias=0.9)
        if stick:
            d = (hand - elbow) / (np.linalg.norm(hand - elbow) + 1e-9)
            sc.capsule(hand, hand + d * stick, 0.035, (225, 225, 225), bias=0.95)


def figure_state(agent, band, now):
    mood = "out" if agent.sits_out else "muted" if agent.muted else "on" if band.enabled else "idle"
    pulse = math.exp(-(now - agent.last_play_t) * 9.0) if mood == "on" else 0.0
    beat = (now * band.bpm / 60.0 / 4.0) % 1.0 if mood == "on" else (now * 0.25) % 1.0
    return mood, pulse, beat


class Stage:
    """The band as five glass cards in a strip above the play area; reports click targets."""

    def __init__(self, band):
        self.band = band
        self.order = sorted(band.agents, key=lambda a: STAGE_ORDER.index(a.name))

    def draw(self, img, rect, now):
        x0, y0, x1, y1 = rect
        gap, margin = 10, 10
        n = len(self.order)
        cw = (x1 - x0 - 2 * margin - gap * (n - 1)) / n
        hits = []
        for i, a in enumerate(self.order):
            cx0 = int(x0 + margin + i * (cw + gap))
            card = (cx0, y0, int(cx0 + cw), y1)
            self._card(img, card, a, now, i, yaw=-((i + 0.5) / n - 0.5) * 0.9)
            hits.append((*card, ("agent", a.name)))
        return hits

    def _card(self, img, rect, a, now, index, yaw):
        x0, y0, x1, y1 = rect
        cw, ch = x1 - x0, y1 - y0
        mood, pulse, beat = figure_state(a, self.band, now)
        quiet = mood in ("muted", "out")
        theme.glass(img, rect, r=18, alpha=0.62 if not quiet else 0.72, tint=theme.tinted(a.color, 0.84 if not quiet else 0.95))
        if mood == "on" and pulse > 0.05:  # the card lights up with each note
            theme.rrect(img, rect, 18, a.color, alpha=0.0, border=a.color, border_alpha=min(1.0, 0.3 + pulse))
        fx0, fx1 = x0 + int(cw * 0.38), x1 - 2
        fy0, fy1 = y0 + 2, y1 - 3
        roi = img[fy0:fy1, fx0:fx1]
        h, w = roi.shape[:2]
        base = roi.copy()
        sc = Scene(roi, int(w * 0.5), h - 4, (h - 4) / 5.0, yaw)
        draw_buddy(sc, a.name, a.color, now, beat, pulse, a.hits % 2, a.hits, a.last_key, mood, index * 1.7)
        sc.flush()
        if quiet:
            gray = cv2.cvtColor(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            roi[:] = cv2.addWeighted(roi, 0.35, gray, 0.65, 0)
            cv2.addWeighted(roi, 0.55, base, 0.45, 0, roi)
        tx = x0 + 14
        theme.text(img, a.name, (tx, y0 + 9), 16, theme.INK if not quiet else theme.MUTED, "bold")
        theme.text(img, ROLE_TEXT.get(a.name, ""), (tx, y0 + 31), 11, theme.MUTED, "medium")
        status = {"out": "You play this", "muted": "Muted, click", "idle": "Ready", "on": a.note or "Playing"}[mood]
        col = {"out": theme.MUTED, "muted": theme.MUTED, "idle": theme.MUTED, "on": theme.mix(a.color, theme.WHITE, 0.55)}[mood]
        theme.text(img, status, (tx, y1 - 35), 12, col, "semi", maxw=int(cw * 0.36))
        theme.meter(img, (tx, y1 - 17, tx + int(cw * 0.24), y1 - 12), pulse if mood == "on" else 0.0, a.color)
