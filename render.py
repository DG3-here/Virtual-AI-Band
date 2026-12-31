"""OpenCV overlay drawing."""
import math

import cv2
import mediapipe as mp
import numpy as np

from strings import midi_name

_v = mp.tasks.vision
HAND_CONN = [(c.start, c.end) for c in _v.HandLandmarksConnections.HAND_CONNECTIONS]
FACE_CONN = np.array([(c.start, c.end) for c in _v.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION])
FINGER_COLORS = {  # BGR, one per finger
    "thumb": (80, 80, 255), "index": (80, 255, 80), "middle": (255, 200, 60),
    "ring": (60, 220, 255), "pinky": (255, 80, 220), "palm": (230, 230, 230),
}


def _finger_of(i):
    if i == 0: return "palm"
    return ["thumb", "index", "middle", "ring", "pinky"][(i - 1) // 4]


def draw_face(img, face):
    seg = face[FACE_CONN].astype(np.int32)  # (M,2,2)
    overlay = img.copy()
    cv2.polylines(overlay, list(seg), False, (200, 170, 90), 1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img)


def draw_hand(img, pts):
    p = pts.astype(np.int32)
    for a, b in HAND_CONN:
        cv2.line(img, tuple(p[a]), tuple(p[b]), FINGER_COLORS[_finger_of(max(a, b))], 2, cv2.LINE_AA)
    for i, pt in enumerate(p):
        cv2.circle(img, tuple(pt), 6 if i in (4, 8, 12, 16, 20) else 4, FINGER_COLORS[_finger_of(i)], -1, cv2.LINE_AA)


def draw_string(img, s, now, label=True):
    amp = s.vibration(now)
    d = s.p2 - s.p1
    length = float(np.linalg.norm(d)) + 1e-6
    normal = np.array([-d[1], d[0]]) / length
    t = np.linspace(0, 1, 40)
    wiggle = amp * np.sin(np.pi * t) * math.sin((now - s.last_pluck) * 60)
    pts = (s.p1[None] + t[:, None] * d[None] + wiggle[:, None] * normal[None]).astype(np.int32)
    hot = amp > 1
    cv2.polylines(img, [pts], False, (80, 255, 255) if hot else (255, 255, 255), 3 if hot else 2, cv2.LINE_AA)
    for e in (s.p1, s.p2):
        cv2.circle(img, tuple(e.astype(int)), 6, (0, 200, 255), -1, cv2.LINE_AA)
    if label:
        mid = ((s.p1 + s.p2) / 2).astype(int)
        cv2.putText(img, midi_name(s.midi), (mid[0] + 8, mid[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)


def draw_preview(img, p1, p2):
    cv2.line(img, tuple(np.int32(p1)), tuple(np.int32(p2)), (0, 255, 0), 2, cv2.LINE_AA)
    cv2.circle(img, tuple(np.int32(p1)), 8, (0, 255, 0), 2, cv2.LINE_AA)


def _text(img, txt, org, scale=0.7, color=(255, 255, 255), thick=2):
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_pose_labels(img, hands, poses):
    """Show the learned gesture label + confidence next to each wrist."""
    for hid, pts in hands.items():
        if hid in poses:
            label, conf = poses[hid]
            x, y = pts[0].astype(int)
            _text(img, f"{label} {conf:.0%}", (x - 30, y + 36), 0.7, (255, 220, 120), 2)
