"""Record labelled hand-pose samples for training the gesture model.

    python collect_gestures.py

Keys 1-5 start recording that pose (press the same key or SPACE to stop), Q saves and quits.
Make each pose with either hand, move it around, tilt it, change the distance - variety = a better model.
Each start/stop is one 'segment'; training evaluates on whole segments it has not seen (no leakage).
"""
import csv
import time
from pathlib import Path

import cv2

import render
from gesture_model import GESTURES, hand_features
from tracking import TrackingPipeline

CSV_PATH = Path(__file__).parent / "data" / "gestures.csv"


def load_existing():
    counts, last_seg = {g: 0 for g in GESTURES}, 0
    if CSV_PATH.exists():
        with open(CSV_PATH) as f:
            for row in csv.reader(f):
                if row and row[0] in counts:
                    counts[row[0]] += 1
                    last_seg = max(last_seg, int(row[1]))
    return counts, last_seg


def main():
    CSV_PATH.parent.mkdir(exist_ok=True)
    counts, seg = load_existing()
    pipe = TrackingPipeline()
    out = open(CSV_PATH, "a", newline="")
    writer = csv.writer(out)
    rec, last_id = None, 0
    print("Keys:", ", ".join(f"{i+1}={g}" for i, g in enumerate(GESTURES)), "| SPACE stop | Q save+quit")

    while True:
        res = pipe.latest(last_id)
        if res is None:
            time.sleep(0.001)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            continue
        last_id = res.id
        frame = res.frame.copy()
        for pts in res.hands.values():
            render.draw_hand(frame, pts)
            if rec:
                writer.writerow([rec, seg, *[f"{v:.5f}" for v in hand_features(pts)]])
                counts[rec] += 1

        lines = [("RECORDING: " + rec.upper() if rec else "Press 1-5 to record a pose", 0.9,
                  (60, 60, 255) if rec else (255, 255, 255))]
        lines += [(f"[{i+1}] {g:<6} {counts[g]:5d} samples", 0.65, (60, 60, 255) if g == rec else (230, 230, 230))
                  for i, g in enumerate(GESTURES)]
        lines.append(("[SPACE] stop   [Q] save + quit", 0.6, (200, 200, 200)))
        h = sum(int(34 * s) + 8 for _, s, _ in lines) + 20
        ov = frame.copy()
        cv2.rectangle(ov, (8, 8), (470, 8 + h), (20, 20, 20), -1)
        cv2.addWeighted(ov, 0.72, frame, 0.28, 0, frame)
        y = 22
        for t, s, c in lines:
            y += int(34 * s)
            cv2.putText(frame, t, (24, y), cv2.FONT_HERSHEY_SIMPLEX, s, c, 2, cv2.LINE_AA)
            y += 8
        cv2.imshow("Gesture data collection", frame)

        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == 32:
            rec = None
        elif ord("1") <= k < ord("1") + len(GESTURES):
            g = GESTURES[k - ord("1")]
            if rec == g:
                rec = None
            else:
                rec, seg = g, seg + 1  # new segment id for every recording burst

    out.close()
    cv2.destroyAllWindows()
    pipe.close()
    print("Saved:", CSV_PATH, counts)


if __name__ == "__main__":
    main()
