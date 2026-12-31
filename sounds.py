"""Procedural sound design: every instrument is synthesized with NumPy - no audio files."""
import numpy as np

from strings import midi_to_freq

SR = 44100
DRUMS = ["kick", "snare", "hihat", "tom1", "tom2", "floor", "crash", "ride"]


def karplus_strong(freq, duration=2.0, decay=0.996, sr=SR, seed=None):
    """Plucked string: noise burst fed through a delay line with a 2-point average."""
    n = max(2, int(round(sr / freq)))
    total = int(sr * duration)
    rng = np.random.default_rng(seed)
    out = np.zeros(total + 1, dtype=np.float32)  # out[0] is a zero pad for the n+1 tap
    burst = rng.uniform(-1, 1, n).astype(np.float32)
    burst -= burst.mean()
    out[1 : n + 1] = burst
    for start in range(n + 1, total + 1, n):
        end = min(start + n, total + 1)
        k = end - start
        out[start:end] = decay * 0.5 * (out[start - n : start - n + k] + out[start - n - 1 : start - n - 1 + k])
    y = out[1:]
    return y * np.linspace(1, 0.0, total, dtype=np.float32) ** 0.3  # gentle tail fade


def _t(dur):
    return np.arange(int(SR * dur)) / SR


def _norm(y, peak=0.9):
    return (y / (np.abs(y).max() + 1e-9) * peak).astype(np.float32)


def _hp_noise(n, seed, order=1):
    x = np.random.default_rng(seed).normal(size=n)
    for _ in range(order):
        x = np.diff(x, prepend=0.0)  # each difference tilts the spectrum toward the highs
    return x


def _sweep(t, f_start, f_end, rate):
    f = f_end + (f_start - f_end) * np.exp(-t * rate)
    return np.sin(2 * np.pi * np.cumsum(f) / SR)


# ---- drums -------------------------------------------------------------------------------------
def kick():
    t = _t(0.5)
    return _norm(_sweep(t, 160, 45, 30) * np.exp(-t * 8) + _hp_noise(len(t), 1) * np.exp(-t * 300) * 0.25)


def snare():
    t = _t(0.3)
    body = np.sin(2 * np.pi * 190 * t) * np.exp(-t * 28) * 0.6 + np.sin(2 * np.pi * 330 * t) * np.exp(-t * 35) * 0.3
    return _norm(_hp_noise(len(t), 2) * np.exp(-t * 20) * 0.8 + body)


def hihat(open_=False):
    t = _t(0.35 if open_ else 0.07)
    return _norm(_hp_noise(len(t), 3, 2) * np.exp(-t * (12 if open_ else 90)), 0.7)


def tom(f0):
    t = _t(0.55)
    return _norm(_sweep(t, f0 * 1.6, f0, 18) * np.exp(-t * 7) + _hp_noise(len(t), 4) * np.exp(-t * 200) * 0.15)


def crash():
    t = _t(1.8)
    return _norm(_hp_noise(len(t), 5, 2) * np.exp(-t * 2.5) * (1 - np.exp(-t * 400)), 0.8)


def ride():
    t = _t(1.3)
    bell = sum(np.sin(2 * np.pi * f * t) for f in (330, 447, 560, 803, 1033)) * np.exp(-t * 4)
    return _norm(bell * 0.3 + _hp_noise(len(t), 6, 2) * np.exp(-t * 9), 0.7)


def drum(name):
    return {"kick": kick, "snare": snare, "hihat": hihat, "crash": crash, "ride": ride,
            "tom1": lambda: tom(190), "tom2": lambda: tom(150), "floor": lambda: tom(105)}[name]()


# ---- pitched instruments (additive synthesis) --------------------------------------------------
def piano(freq):
    t = _t(3.0)
    y = np.zeros_like(t)
    for h in range(1, 11):
        f = freq * h * np.sqrt(1 + 1e-4 * h * h)  # slight string inharmonicity
        if f > 9000:
            break
        decay = (0.8 + 0.55 * (h - 1)) * (1 + freq / 1500)
        y += np.sin(2 * np.pi * f * t) * np.exp(-t * decay) / h ** 1.15
        y += 0.5 * np.sin(2 * np.pi * f * 1.0015 * t) * np.exp(-t * decay) / h ** 1.15  # 2nd string: chorus
    y *= np.minimum(t / 0.004, 1.0)
    y += _hp_noise(len(t), 7) * np.exp(-t * 120) * 0.03  # hammer thump
    return _norm(y)


def bass(freq):
    t = _t(1.4)
    y = np.sin(2 * np.pi * freq * t) + 0.5 * np.sin(4 * np.pi * freq * t) + 0.25 * np.sin(6 * np.pi * freq * t)
    return _norm(y * np.exp(-t * 3.2) * np.minimum(t / 0.006, 1.0))


def lead(freq):
    """Vibraphone-like soft lead with tremolo."""
    t = _t(2.0)
    y = sum(a * np.sin(2 * np.pi * freq * r * t) * np.exp(-t * d) for r, a, d in ((1, 1.0, 1.8), (2, 0.3, 2.5), (4, 0.2, 4.0)))
    return _norm(y * (1 + 0.15 * np.sin(2 * np.pi * 5.5 * t)) * np.minimum(t / 0.012, 1.0), 0.8)


def make(kind, key):
    if kind == "drum":
        return drum(key)
    f = midi_to_freq(key)
    return {"guitar": lambda: karplus_strong(f), "piano": lambda: piano(f),
            "bass": lambda: bass(f), "lead": lambda: lead(f)}[kind]()


class SoundBank:
    """Lazily synthesized, cached note/drum buffers."""

    def __init__(self):
        self.cache = {}

    def get(self, kind, key):
        k = (kind, key)
        if k not in self.cache:
            self.cache[k] = make(kind, key)
        return self.cache[k]

    def prewarm(self):
        """Render everything the instruments and the band can ask for, so nothing stalls mid-song."""
        for d in DRUMS: self.get("drum", d)
        for m in range(40, 97): self.get("guitar", m)
        for m in range(48, 85): self.get("piano", m)
        for m in range(28, 65): self.get("bass", m)
        for m in range(60, 97): self.get("lead", m)
