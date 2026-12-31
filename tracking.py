"""Threaded camera + MediaPipe tracking with One-Euro smoothing and stable hand IDs."""
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

MODELS = Path(__file__).parent / "models"
URLS = {
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
}
INFER_W = 640          # frames are downscaled to this width for inference (landmarks are normalized)
FACE_EVERY = 3         # run the (slower, slow-moving) face model every N frames
HOLD_FRAMES = 4        # keep a hand this many frames after detection drops out


def _model(name):
    path = MODELS / name
    if not path.exists():
        MODELS.mkdir(exist_ok=True)
        print(f"Downloading {name} ...")
        urllib.request.urlretrieve(URLS[name], path)
    return str(path)


class OneEuro:
    """Adaptive low-pass: heavy smoothing when still (kills jitter), light when moving (kills lag)."""

    def __init__(self, mincut=2.0, beta=0.03, dcut=1.0):
        self.mincut, self.beta, self.dcut = mincut, beta, dcut
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(cut, dt):
        return 1.0 / (1.0 + (1.0 / (2 * np.pi * cut)) / dt)

    def __call__(self, x, t):
        if self.x is None:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return x
        dt = max(t - self.t, 1e-3)
        dx = (x - self.x) / dt
        self.dx = self._alpha(self.dcut, dt) * dx + (1 - self._alpha(self.dcut, dt)) * self.dx
        speed = np.linalg.norm(self.dx, axis=-1, keepdims=True)
        a = self._alpha(self.mincut + self.beta * speed, dt)
        self.x = a * x + (1 - a) * self.x
        self.t = t
        return self.x.copy()


class _Track:
    def __init__(self):
        self.filter = OneEuro(2.0, 0.03)
        self.pts = None
        self.missed = 0


class Result:
    __slots__ = ("id", "frame", "t", "hands", "face", "infer_ms")


class TrackingPipeline:
    """Camera thread grabs the freshest frame; tracking thread processes it; main thread reads results."""

    def __init__(self, cam=0, width=1280, height=720):
        self.cap = cv2.VideoCapture(cam)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self.cap.isOpened():
            raise SystemExit("Cannot open camera (check macOS camera permission for your terminal/IDE).")
        ok, f = self.cap.read()
        self.height, self.width = f.shape[:2]

        v, base = mp.tasks.vision, mp.tasks.BaseOptions
        self.hand_model = v.HandLandmarker.create_from_options(v.HandLandmarkerOptions(
            base_options=base(model_asset_path=_model("hand_landmarker.task")),
            running_mode=v.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=0.4, min_hand_presence_confidence=0.4, min_tracking_confidence=0.4))
        self.face_model = v.FaceLandmarker.create_from_options(v.FaceLandmarkerOptions(
            base_options=base(model_asset_path=_model("face_landmarker.task")),
            running_mode=v.RunningMode.VIDEO, num_faces=1,
            min_face_detection_confidence=0.4, min_face_presence_confidence=0.4, min_tracking_confidence=0.4))

        self._lock = threading.Lock()
        self._latest_frame = None
        self._frame_seq = 0
        self._result = None
        self._stop = False
        self._tracks = {}          # hand id -> _Track
        self._face_filter = OneEuro(1.5, 0.01)
        self._face = None
        threading.Thread(target=self._camera_loop, daemon=True).start()
        threading.Thread(target=self._track_loop, daemon=True).start()

    # ---- threads ----
    def _camera_loop(self):
        while not self._stop:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.005)
                continue
            frame = cv2.flip(frame, 1)
            with self._lock:
                self._latest_frame = (frame, time.perf_counter())
                self._frame_seq += 1

    def _track_loop(self):
        last_seq, n, t0 = -1, 0, time.perf_counter()
        while not self._stop:
            with self._lock:
                seq, item = self._frame_seq, self._latest_frame
            if item is None or seq == last_seq:
                time.sleep(0.001)
                continue
            last_seq = seq
            frame, t = item
            s = time.perf_counter()
            ts_ms = int((t - t0) * 1000)
            small = cv2.resize(frame, (INFER_W, int(INFER_W * self.height / self.width)), interpolation=cv2.INTER_AREA)
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
            hres = self.hand_model.detect_for_video(img, ts_ms)
            if n % FACE_EVERY == 0:
                fres = self.face_model.detect_for_video(img, ts_ms)
                if fres.face_landmarks:
                    raw = np.array([[p.x, p.y] for p in fres.face_landmarks[0]], dtype=np.float32) * (self.width, self.height)
                    self._face = self._face_filter(raw, t)
                else:
                    self._face = None
                    self._face_filter = OneEuro(1.5, 0.01)
            n += 1
            hands = self._update_hands(hres, t)
            r = Result()
            r.id, r.frame, r.t, r.hands, r.face = n, frame, t, hands, self._face
            r.infer_ms = (time.perf_counter() - s) * 1000
            with self._lock:
                self._result = r

    def _update_hands(self, hres, t):
        """Match detections to persistent hand IDs by wrist proximity, smooth, and hold briefly on dropout."""
        scale = np.array([self.width, self.height], dtype=np.float32)
        dets = [np.array([[p.x, p.y] for p in lms], dtype=np.float32) * scale for lms in hres.hand_landmarks]
        free = [0, 1]
        assigned = {}
        # greedy nearest-wrist matching to existing tracks
        pairs = sorted(
            ((np.linalg.norm(d[0] - tr.pts[0]), i, hid) for i, d in enumerate(dets)
             for hid, tr in self._tracks.items() if tr.pts is not None),
            key=lambda x: x[0])
        used_d, used_h = set(), set()
        for dist, i, hid in pairs:
            if i in used_d or hid in used_h or dist > 0.35 * self.width:
                continue
            assigned[hid] = dets[i]
            used_d.add(i); used_h.add(hid)
        for i, d in enumerate(dets):
            if i in used_d:
                continue
            for hid in free:
                if hid not in assigned and hid not in used_h and not (hid in self._tracks and self._tracks[hid].missed < HOLD_FRAMES and self._tracks[hid].pts is not None):
                    assigned[hid] = d; used_h.add(hid); break
            else:
                for hid in free:
                    if hid not in assigned:
                        assigned[hid] = d; break
        out = {}
        for hid in free:
            tr = self._tracks.setdefault(hid, _Track())
            if hid in assigned:
                tr.pts = tr.filter(assigned[hid], t)
                tr.missed = 0
            else:
                tr.missed += 1
                if tr.missed > HOLD_FRAMES:
                    tr.pts = None
                    tr.filter = OneEuro(2.0, 0.03)
            if tr.pts is not None:
                out[hid] = tr.pts
        return out

    # ---- main-thread API ----
    def latest(self, after_id=0):
        with self._lock:
            r = self._result
        return r if (r is not None and r.id != after_id) else None

    def close(self):
        self._stop = True
        time.sleep(0.1)
        self.cap.release()
        self.hand_model.close()
        self.face_model.close()
