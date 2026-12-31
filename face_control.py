"""Face -> sound control: mouth openness drives vibrato."""
import numpy as np

UPPER_INNER_LIP, LOWER_INNER_LIP = 13, 14
FOREHEAD, CHIN = 10, 152
CLOSED, FULL = 0.025, 0.10  # lip gap / face height: at or below CLOSED = 0, at or above FULL = 1


def mouth_open_ratio(face):
    """Inner-lip gap divided by face height (so it doesn't depend on distance to the camera)."""
    gap = np.linalg.norm(face[UPPER_INNER_LIP] - face[LOWER_INNER_LIP])
    height = np.linalg.norm(face[FOREHEAD] - face[CHIN]) + 1e-6
    return float(gap / height)


class MouthControl:
    def __init__(self, smooth=0.35):
        self.smooth = smooth
        self.value = 0.0

    def update(self, face):
        """face: (N,2) px array or None. Returns smoothed 0..1 mouth-open amount."""
        target = 0.0
        if face is not None:
            target = min(max((mouth_open_ratio(face) - CLOSED) / (FULL - CLOSED), 0.0), 1.0)
        self.value += (target - self.value) * self.smooth
        if self.value < 0.01:
            self.value = 0.0
        return self.value
