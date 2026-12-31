"""Music theory helpers: key finding (Krumhansl-Schmuckler), chord progressions, scales."""
import numpy as np

# Krumhansl & Kessler (1982) key profiles: how well each pitch class fits a major / minor key
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# (root offset in semitones from the tonic, chord is minor?)
PROGRESSIONS = {
    "major": [(0, False), (7, False), (9, True), (5, False)],   # I  V  vi IV
    "minor": [(0, True), (8, False), (3, False), (10, False)],  # i  VI III VII
}
HALF_LIFE_S = 12.0  # older notes fade from the key estimate, so the jam can follow a key change


def detect_key(hist):
    """hist: 12-bin pitch-class weights -> (tonic pitch class, 'major'|'minor', correlation)."""
    best = (0, "major", -2.0)
    for tonic in range(12):
        for mode, prof in (("major", MAJOR), ("minor", MINOR)):
            r = float(np.corrcoef(hist, np.roll(prof, tonic))[0, 1])
            if r > best[2]:
                best = (tonic, mode, r)
    return best


class KeyTracker:
    def __init__(self):
        self.hist = np.zeros(12)
        self.t = None

    def add(self, midi, t):
        if self.t is not None:
            self.hist *= 0.5 ** ((t - self.t) / HALF_LIFE_S)
        self.t = t
        self.hist[midi % 12] += 1.0

    def key(self, current=None):
        """Returns (tonic, mode, r) or None until enough evidence. Switching key needs a clear win."""
        if self.hist.sum() < 3.0 or (self.hist > 0.3).sum() < 3:
            return current
        cand = detect_key(self.hist)
        if current is None:
            return cand
        cur_r = float(np.corrcoef(self.hist, np.roll(MAJOR if current[1] == "major" else MINOR, current[0]))[0, 1])
        return cand if cand[2] > cur_r + 0.08 else (current[0], current[1], cur_r)


def chord_midis(key, bar):
    """-> (bass midi in E2..D#3, [triad tones in C4..B4]) for this bar of the progression."""
    tonic, mode, _ = key
    offset, minor = PROGRESSIONS[mode][bar % 4]
    root_pc = (tonic + offset) % 12
    triad = [root_pc, (root_pc + (3 if minor else 4)) % 12, (root_pc + 7) % 12]
    bass = 40 + (root_pc - 40) % 12
    return bass, [60 + (pc - 60) % 12 for pc in triad]


SCALE_STEPS = {"major": [0, 2, 4, 5, 7, 9, 11], "minor": [0, 2, 3, 5, 7, 8, 10]}


def scale_midis(key, lo, hi):
    """All MIDI notes between lo and hi that belong to the key's scale."""
    tonic, mode, _ = key
    pcs = {(tonic + s) % 12 for s in SCALE_STEPS[mode]}
    return [m for m in range(lo, hi + 1) if m % 12 in pcs]


def snap_to_scale(midi, key, lo=60, hi=96):
    notes = scale_midis(key, lo, hi)
    return min(notes, key=lambda m: abs(m - midi))


AUTO_KEYS = [(9, "minor", 1.0), (0, "major", 1.0), (2, "minor", 1.0), (7, "major", 1.0), (4, "minor", 1.0), (5, "major", 1.0)]


def chord_name(key, bar):
    """e.g. 'Am', 'F', 'C', 'G' for the chord of this bar of the progression."""
    tonic, mode, _ = key
    offset, minor = PROGRESSIONS[mode][bar % 4]
    return NAMES[(tonic + offset) % 12] + ("m" if minor else "")
