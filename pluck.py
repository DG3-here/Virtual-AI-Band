"""Pluck detection: a fingertip changing sides of a string line (with hysteresis) inside the string's span."""
import numpy as np

FINGERTIPS = (4, 8, 12, 16, 20)
COOLDOWN = 0.08      # seconds before the same string can retrigger
DEADBAND = 6.0       # px either side of the line that counts as "still on the previous side" (chosen with benchmark.py)
END_MARGIN = 14.0    # px beyond each endpoint where a crossing still counts
MAX_GAP = 0.25       # s; older previous samples are discarded
STRONG_SPEED = 2200  # px/s for full volume


def segments_intersect(a, b, c, d):
    """True if segment ab properly crosses segment cd."""
    def ccw(p, q, r):
        return (r[1] - p[1]) * (q[0] - p[0]) - (q[1] - p[1]) * (r[0] - p[0])
    return (ccw(a, c, d) * ccw(b, c, d) < 0) and (ccw(a, b, c) * ccw(a, b, d) < 0)


class PluckDetector:
    def __init__(self):
        self.prev = {}   # (hand, finger) -> (pos, time)
        self.side = {}   # (hand, finger, string uid) -> +1 / -1

    def update(self, hands, busy, strings, now):
        """hands: {id: (21,2)}, busy: {id: bool} (drawing hand can't pluck). Returns [(string, strength, hand_id)]."""
        events = {}
        live_keys = set()
        live_uids = {s.uid for s in strings}
        for hid, pts in hands.items():
            for f in FINGERTIPS:
                cur = pts[f]
                pk = (hid, f)
                prev = self.prev.get(pk)
                self.prev[pk] = (cur.copy(), now)
                live_keys.add(pk)
                valid_prev = prev is not None and now - prev[1] < MAX_GAP
                for s in strings:
                    d = s.p2 - s.p1
                    length = float(np.linalg.norm(d))
                    if length < 1:
                        continue
                    u = d / length
                    n = np.array([-u[1], u[0]])
                    rel = cur - s.p1
                    dist, along = float(rel @ n), float(rel @ u)
                    sk = (hid, f, s.uid)
                    old = self.side.get(sk)
                    new = 1 if dist > DEADBAND else -1 if dist < -DEADBAND else old
                    if new is not None:
                        self.side[sk] = new
                    if not (valid_prev and old is not None and new is not None and new != old):
                        continue
                    if busy.get(hid) or now - s.last_pluck < COOLDOWN:
                        continue
                    # where along the string did the crossing happen?
                    prel = prev[0] - s.p1
                    pd, pa = float(prel @ n), float(prel @ u)
                    frac = pd / (pd - dist) if abs(pd - dist) > 1e-6 else 1.0
                    cross = pa + frac * (along - pa)
                    if -END_MARGIN <= cross <= length + END_MARGIN:
                        speed = float(np.linalg.norm(cur - prev[0])) / max(now - prev[1], 1e-3)
                        strength = min(1.0, 0.25 + 0.75 * speed / STRONG_SPEED)
                        if s.uid not in events or strength > events[s.uid][1]:
                            events[s.uid] = (s, strength, hid)
        for k in list(self.prev):
            if k not in live_keys:
                del self.prev[k]
        for k in list(self.side):
            if k[2] not in live_uids or (k[0], k[1]) not in live_keys:
                del self.side[k]
        return list(events.values())
