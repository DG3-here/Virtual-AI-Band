"""Real-time mixer: sample voices (with groups, release, delay), 
vibrato, palm-mute and a tracking->sound latency probe. Device-free Mixer is testable headless."""
import threading
import time
from collections import deque

import numpy as np
import sounddevice as sd

from sounds import SR, SoundBank, karplus_strong  # noqa: F401  (karplus_strong re-exported)

VIB_RATE_HZ = 5.5     # vibrato speed
VIB_MAX_DEPTH = 0.03  # +-3% playback rate (about +-50 cents) at full mouth-open
MUTE_DECAY = 0.7      # per 256-sample block while palm-muting
RELEASE_DECAY = 0.82  # per block after a key / note is released
FAST_DECAY = 0.45     # band switched off: gone in ~30 ms instead of ringing on
KIND_GAIN = {"drum": 0.9, "piano": 0.7, "bass": 0.9, "lead": 0.6, "guitar": 0.7}
BAND_GAIN = 0.55      # AI band sits behind the player


class Voice:
    __slots__ = ("buf", "pos", "gain", "tcap", "group", "releasing", "band")

    def __init__(self, buf, gain, tcap, group, band, delay_samples):
        self.buf, self.gain, self.tcap, self.group, self.band = buf, gain, tcap, group, band
        self.pos = -float(delay_samples)  # negative = scheduled to start a little later (sample-accurate)
        self.releasing = False


class Mixer:
    MAX_VOICES = 48

    def __init__(self):
        self.voices = []
        self.lock = threading.Lock()
        self.vibrato = 0.0   # target 0..1; applies to the player's voices only
        self.muted = False   # palm-mute: damps the player's voices (not the band)
        self.latencies_ms = deque(maxlen=80)
        self._depth = 0.0
        self._phase = 0.0

    def add(self, buf, gain, t_capture=None, group=None, band=False, delay=0.0):
        with self.lock:
            self.voices.append(Voice(buf, gain, t_capture, group, band, delay * SR))
            if len(self.voices) > self.MAX_VOICES:
                self.voices.pop(0)

    def release(self, group):
        with self.lock:
            for v in self.voices:
                if v.group == group:
                    v.releasing = True

    def silence_band(self):
        """Band switched off: drop notes that haven't started and fade the ringing ones out fast."""
        with self.lock:
            self.voices = [v for v in self.voices if not (v.band and v.pos < 0)]
            for v in self.voices:
                if v.band:
                    v.releasing = 2

    def render(self, frames, dac_delay=0.0):
        self._depth += (self.vibrato - self._depth) * 0.2  # smooth: no zipper noise
        w = 2 * np.pi * VIB_RATE_HZ / SR
        rates = 1.0 + self._depth * VIB_MAX_DEPTH * np.sin(self._phase + w * np.arange(frames))
        self._phase = (self._phase + w * frames) % (2 * np.pi)
        steps_vib = np.concatenate(([0.0], np.cumsum(rates)[:-1]))
        adv_vib = float(rates.sum())
        steps_plain = np.arange(frames, dtype=np.float64)
        now = time.perf_counter()

        mix = np.zeros(frames, dtype=np.float32)
        with self.lock:
            alive = []
            for v in self.voices:
                steps, adv = (steps_plain, float(frames)) if v.band else (steps_vib, adv_vib)
                buf = v.buf
                idx = v.pos + steps
                i0 = np.floor(idx).astype(np.int64)
                lo = int(np.searchsorted(i0, 0))               # first sample that has started
                hi = int(np.searchsorted(i0, len(buf) - 1))    # first sample past the end
                if hi > lo:
                    if v.tcap is not None:  # first audible block: time since the camera frame
                        self.latencies_ms.append((now - v.tcap + dac_delay) * 1000.0)
                        v.tcap = None
                    fr = (idx[lo:hi] - i0[lo:hi]).astype(np.float32)
                    mix[lo:hi] += (buf[i0[lo:hi]] * (1 - fr) + buf[i0[lo:hi] + 1] * fr) * v.gain
                v.pos += adv
                if v.releasing:
                    v.gain *= FAST_DECAY if v.releasing == 2 else RELEASE_DECAY
                elif self.muted and not v.band:
                    v.gain *= MUTE_DECAY
                if v.pos < len(buf) - 1 and v.gain > 1e-3:
                    alive.append(v)
            self.voices = alive

        return np.tanh(mix)

    def latency_stats(self):
        """(median ms, p95 ms, n) of recent notes, or None."""
        if not self.latencies_ms:
            return None
        a = np.array(self.latencies_ms)
        return float(np.median(a)), float(np.percentile(a, 95)), len(a)


class AudioEngine:
    def __init__(self):
        self.mixer = Mixer()
        self.bank = SoundBank()
        self.bank.prewarm()
        self.stream = sd.OutputStream(samplerate=SR, channels=1, dtype="float32", callback=self._cb,
                                      blocksize=256, latency="low")
        self.stream.start()

    def play_sound(self, kind, key, strength=0.8, t_capture=None, group=None, band=False, delay=0.0):
        """kind: guitar|piano|bass|lead (key = MIDI note) or drum (key = pad name)."""
        gain = KIND_GAIN[kind] * (0.25 + 0.6 * strength) * (BAND_GAIN if band else 1.0)
        self.mixer.add(self.bank.get(kind, key), gain, t_capture, group, band, delay)

    def release(self, group):
        self.mixer.release(group)

    def silence_band(self):
        self.mixer.silence_band()

    def set_vibrato(self, amount):
        self.mixer.vibrato = float(min(max(amount, 0.0), 1.0))

    def set_muted(self, muted):
        self.mixer.muted = bool(muted)

    def latency_stats(self):
        return self.mixer.latency_stats()

    def _cb(self, outdata, frames, time_info, status):
        try:
            dac = max(0.0, time_info.outputBufferDacTime - time_info.currentTime)
        except Exception:
            dac = 0.0
        outdata[:, 0] = self.mixer.render(frames, dac)

    def close(self):
        self.stream.stop()
        self.stream.close()
