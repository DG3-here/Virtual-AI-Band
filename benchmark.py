"""Pluck-detection benchmark on simulated fingertips (no camera needed, fully reproducible).

    python benchmark.py

Simulates a fingertip at 30 FPS with Gaussian landmark jitter, passed through the same One-Euro filter
as the live tracker, then through PluckDetector. Reports:
  recall      - swipes across the string that produced a note            (want ~100%)
  double-fire - swipes that produced MORE than one note                  (want 0%)
  false trig. - notes fired when the finger never crossed the string     (want 0%)
"""
import sys

import numpy as np

from pluck import PluckDetector
from strings import GuitarString
from tracking import OneEuro

FPS = 30
SPEEDS = [150, 400, 1000, 2500]   # px/s
SIGMAS = [0, 1, 2, 4]             # landmark jitter, px (std dev)
TRIALS = 300
STRING = (np.array([200.0, 300.0]), np.array([600.0, 300.0]))


def swipe(x, speed, y0=380.0, y1=220.0):
    step = speed / FPS
    ys = np.arange(y0, y1, -step)
    return np.array([[x, y] for y in np.concatenate([[y0] * 4, ys, [y1] * 4])])


def hover(x, y=294.0, frames=60):
    return np.array([[x, y]] * frames)


def approach_retreat(x, closest=296.0):
    down = np.arange(380.0, closest, -400 / FPS)
    return np.array([[x, y] for y in np.concatenate([down, down[::-1]])])


def count_events(path, rng, sigma):
    det, filt = PluckDetector(), OneEuro(2.0, 0.03)
    s = GuitarString(STRING[0].copy(), STRING[1].copy())
    n = 0
    for i, p in enumerate(path):
        t = i / FPS
        q = filt((p + rng.normal(0, sigma, 2)).astype(np.float32), t)
        hand = np.tile(np.array([0.0, 1000.0], np.float32), (21, 1))  # other fingertips parked far away
        hand[8] = q
        for ev in det.update({0: hand}, {}, [s], t):
            ev[0].last_pluck = t  # the app does this via StringManager.pluck -> enables the cooldown
            n += 1
    return n


def main():
    rng = np.random.default_rng(0)
    rows = []
    for sigma in SIGMAS:
        rec, dbl = [], []
        for sp in SPEEDS:
            c = np.array([count_events(swipe(rng.uniform(230, 570), sp), rng, sigma) for _ in range(TRIALS)])
            rec.append((c >= 1).mean()); dbl.append((c > 1).mean())
        fp_hover = np.mean([count_events(hover(rng.uniform(230, 570)), rng, sigma) > 0 for _ in range(TRIALS)])
        fp_miss = np.mean([count_events(swipe(rng.uniform(645, 740), 400), rng, sigma) > 0 for _ in range(TRIALS)])
        fp_appr = np.mean([count_events(approach_retreat(rng.uniform(230, 570)), rng, sigma) > 0 for _ in range(TRIALS)])
        rows.append((sigma, rec, max(dbl), fp_hover, fp_miss, fp_appr))

    print(f"Simulated, {TRIALS} trials per cell, {FPS} FPS, One-Euro filtered, string length 400 px\n")
    print("| jitter (px) | " + " | ".join(f"recall @{s} px/s" for s in SPEEDS) + " | double-fire | false trig.: hover 6 px above | swipe past string end | approach and retreat |")
    print("|---|" + "---|" * (len(SPEEDS) + 4))
    for sigma, rec, dbl, h, m, a in rows:
        print(f"| {sigma} | " + " | ".join(f"{r:.0%}" for r in rec) + f" | {dbl:.1%} | {h:.1%} | {m:.1%} | {a:.1%} |")


if __name__ == "__main__":
    sys.exit(main())
