"""Virtual guitar strings: geometry, pitch mapping, vibration state."""
import itertools
import math
import time
from dataclasses import dataclass, field

import numpy as np

# Semitone offsets from C; frequencies built from MIDI note numbers.
SCALES = {
    "C major pentatonic": [0, 2, 4, 7, 9],
    "A minor pentatonic": [9, 0, 2, 4, 7],
    "C major": [0, 2, 4, 5, 7, 9, 11],
    "Chromatic": list(range(12)),
}
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def build_notes(scale_name, low_midi=48, octaves=3):
    """MIDI notes (ascending) in the scale over `octaves` octaves starting at low_midi (C3)."""
    offs = sorted(SCALES[scale_name])
    notes = [low_midi + 12 * o + s for o in range(octaves) for s in offs]
    return sorted(set(notes)) + [low_midi + 12 * octaves]


def midi_to_freq(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def midi_name(m):
    return f"{NAMES[m % 12]}{m // 12 - 1}"


_uid = itertools.count(1)


@dataclass
class GuitarString:
    p1: np.ndarray
    p2: np.ndarray
    midi: int = 60
    last_pluck: float = -1e9
    amp: float = 0.0  # visual vibration amplitude (px)
    uid: int = field(default_factory=lambda: next(_uid))

    @property
    def length(self):
        return float(np.linalg.norm(self.p2 - self.p1))

    @property
    def freq(self):
        return midi_to_freq(self.midi)

    def vibration(self, now):
        """Current visual displacement amplitude (decays exponentially after a pluck)."""
        return self.amp * math.exp(-(now - self.last_pluck) * 3.5)


def trigger_vibration(s, strength, now):
    s.last_pluck = now
    s.amp = 6 + 24 * strength


class StringManager:
    MIN_LEN = 70
    MAX_STRINGS = 12

    def __init__(self, frame_w):
        self.strings = []
        self.frame_w = frame_w
        self.scale_names = list(SCALES)
        self.scale_idx = 0
        self.notes = build_notes(self.scale_names[0])

    @property
    def scale_name(self):
        return self.scale_names[self.scale_idx]

    def pitch_for_length(self, length):
        """Longer string -> lower note. Log-scale like a real string (double length = octave down),
        so strings that differ by ~30% in length land on different notes."""
        lo, hi = self.MIN_LEN, self.frame_w * 0.6
        t = math.log(min(max(length, lo), hi) / lo) / math.log(hi / lo)  # 0 = shortest, 1 = longest
        return self.notes[int(round((1.0 - t) * (len(self.notes) - 1)))]

    def add(self, p1, p2):
        if float(np.linalg.norm(np.asarray(p2) - np.asarray(p1))) < self.MIN_LEN:
            return None
        s = GuitarString(np.array(p1, dtype=np.float32), np.array(p2, dtype=np.float32))
        s.midi = self.pitch_for_length(s.length)
        self.strings.append(s)
        if len(self.strings) > self.MAX_STRINGS:
            self.strings.pop(0)
        return s

    def undo(self):
        if self.strings:
            self.strings.pop()

    def clear(self):
        self.strings.clear()

    def cycle_scale(self):
        self.scale_idx = (self.scale_idx + 1) % len(self.scale_names)
        self.notes = build_notes(self.scale_name)
        for s in self.strings:
            s.midi = self.pitch_for_length(s.length)

    def pluck(self, s, strength, now):
        trigger_vibration(s, strength, now)
