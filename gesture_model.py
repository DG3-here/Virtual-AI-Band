"""Learned hand-pose recognition: landmark features, a tiny MLP (numpy inference), temporal stabilizer.

The network is trained offline by train_gestures.py (scikit-learn) on data you record with
collect_gestures.py, then exported as plain weight matrices so runtime needs only NumPy.
"""
from pathlib import Path

import numpy as np

GESTURES = ["open", "fist", "point", "peace", "pinch"]
MODEL_PATH = Path(__file__).parent / "assets" / "gesture_mlp.npz"
N_FEATURES = 40


def hand_features(pts, mirror=False):
    """21 landmarks (px) -> 40 features invariant to translation, scale and in-plane rotation.

    Landmarks are expressed in a hand-centred frame: origin = wrist, 'up' axis = wrist -> middle-finger
    base, unit length = that distance. Features are the (along, across) coordinates of landmarks 1..20.
    `mirror=True` flips left/right so one set of training data covers both hands.
    """
    p = np.asarray(pts, dtype=np.float64)[:21]
    p = p - p[0]
    ref = p[9]
    size = np.linalg.norm(ref) + 1e-6
    u = ref / size
    v = np.array([-u[1], u[0]])
    a = p[1:] @ u / size
    b = p[1:] @ v / size
    if mirror:
        b = -b
    return np.concatenate([a, b]).astype(np.float32)


def augment_features(X, rng, copies=4, noise=0.02, max_rot_deg=12.0):
    """Random mirror + small in-plane rotation + landmark noise. Returns originals + augmented copies."""
    out = [X]
    for _ in range(copies):
        a, b = X[:, :20].copy(), X[:, 20:].copy()
        flip = rng.random(len(X)) < 0.5
        b[flip] *= -1
        th = np.deg2rad(rng.uniform(-max_rot_deg, max_rot_deg, len(X)))[:, None]
        a, b = a * np.cos(th) - b * np.sin(th), a * np.sin(th) + b * np.cos(th)
        out.append(np.concatenate([a, b], axis=1) + rng.normal(0, noise, X.shape))
    return np.concatenate(out).astype(np.float32)


class GestureClassifier:
    def __init__(self, layers, classes, meta=None):
        self.layers = layers  # [(W, b), ...]; ReLU between layers, softmax at the end
        self.classes = list(classes)
        self.meta = meta or {}

    @classmethod
    def load(cls, path=MODEL_PATH):
        path = Path(path)
        if not path.exists():
            return None
        d = np.load(path, allow_pickle=False)
        layers = [(d[f"W{i}"], d[f"b{i}"]) for i in range(int(d["n_layers"]))]
        meta = {"cv_accuracy": float(d["cv_accuracy"])} if "cv_accuracy" in d else {}
        return cls(layers, [str(c) for c in d["classes"]], meta)

    def predict_proba_features(self, x):
        x = np.asarray(x, dtype=np.float64)
        for W, b in self.layers[:-1]:
            x = np.maximum(0.0, x @ W + b)
        z = x @ self.layers[-1][0] + self.layers[-1][1]
        z = z - z.max(axis=-1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=-1, keepdims=True)

    def predict_proba(self, pts):
        return self.predict_proba_features(hand_features(pts))


class GestureStabilizer:
    """Turns noisy per-frame predictions into a steady label per hand:
    EMA of probabilities + a new label must win confidently for `switch_frames` frames in a row."""

    def __init__(self, clf, alpha=0.5, switch_frames=3, min_conf=0.55):
        self.clf, self.alpha, self.switch_frames, self.min_conf = clf, alpha, switch_frames, min_conf
        self.state = {}

    def update(self, hands):
        """hands: {hid: (21,2)} -> {hid: (label, confidence)}"""
        out = {}
        for hid, pts in hands.items():
            p = self.clf.predict_proba(pts)
            st = self.state.get(hid)
            if st is None:
                st = self.state[hid] = {"p": p, "label": int(np.argmax(p)), "cand": None, "n": 0}
            else:
                st["p"] = self.alpha * p + (1 - self.alpha) * st["p"]
            top = int(np.argmax(st["p"]))
            if top != st["label"] and st["p"][top] >= self.min_conf:
                st["n"] = st["n"] + 1 if st["cand"] == top else 1
                st["cand"] = top
                if st["n"] >= self.switch_frames:
                    st["label"], st["cand"], st["n"] = top, None, 0
            else:
                st["cand"], st["n"] = None, 0
            out[hid] = (self.clf.classes[st["label"]], float(st["p"][st["label"]]))
        for hid in list(self.state):
            if hid not in hands:
                del self.state[hid]
        return out
