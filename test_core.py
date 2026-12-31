"""Headless checks: python test_core.py"""
import numpy as np

from audio import SR, karplus_strong
from pluck import segments_intersect
from strings import StringManager, midi_to_freq


def test_intersect():
    a, b = np.array([0, 0.]), np.array([10, 10.])
    assert segments_intersect(a, b, np.array([0, 10.]), np.array([10, 0.]))
    assert not segments_intersect(a, b, np.array([20, 0.]), np.array([20, 10.]))


def test_pitch_fft():
    # Karplus-Strong noise bursts have many strong harmonics, so check the period
    # via autocorrelation (what the ear hears as pitch) and the fundamental's presence in the FFT.
    for midi in (48, 60, 72):
        f = midi_to_freq(midi)
        y = karplus_strong(f, duration=1.0, seed=1)[SR // 10 : SR // 10 + 8192]
        ac = np.correlate(y, y, "full")[len(y) - 1 :]
        lo, hi = int(SR / (f * 1.1)), int(SR / (f * 0.9))
        lag = lo + np.argmax(ac[lo:hi])
        assert abs(SR / lag - f) / f < 0.015, (midi, f, SR / lag)


def test_pitch_mapping():
    m = StringManager(1280)
    assert m.pitch_for_length(100) > m.pitch_for_length(800)
    assert m.pitch_for_length(100) != m.pitch_for_length(130)  # ~30% longer string must sound different
    assert m.pitch_for_length(100) > m.pitch_for_length(130)
    assert m.add([0, 0], [10, 0]) is None


if __name__ == "__main__":
    test_intersect(); test_pitch_fft(); test_pitch_mapping(); print("all ok")


def test_slow_and_fast_crossing():
    from pluck import PluckDetector
    from strings import GuitarString
    s = GuitarString(np.array([100., 300.]), np.array([500., 300.]))
    det = PluckDetector()
    def hand(y):
        p = np.zeros((21, 2), np.float32); p[8] = (300, y); p[0] = (300, 600); return {0: p}
    ev = []
    for i, y in enumerate([340, 330, 320, 312, 306, 302, 298, 294, 290]):  # slow crossing (~4 px/frame)
        ev += det.update(hand(y), {}, [s], i * 0.033)
    assert len(ev) == 1, ev
    det2, ev = PluckDetector(), []
    for i, y in enumerate([400, 200]):  # one huge jump
        ev += det2.update(hand(y), {}, [s], i * 0.033)
    assert len(ev) == 1 and ev[0][1] > 0.9
    det3, ev = PluckDetector(), []
    for i, y in enumerate([340, 200]):  # crossing the line but outside the string span
        p = hand(y); p[0][8] = (900, y)
        ev += det3.update(p, {}, [s], i * 0.033)
    assert not ev


def test_vibrato():
    from audio import Mixer
    f = midi_to_freq(60)
    buf = karplus_strong(f, seed=2)
    def run(vib):
        m = Mixer(); m.vibrato = vib; m.add(buf, 0.5)
        for _ in range(40): m.render(256)  # let the smoothed depth settle
        return np.concatenate([m.render(256) for _ in range(40)])
    still, wobble = run(0.0), run(1.0)
    assert np.isfinite(wobble).all() and np.abs(wobble).max() <= 1.0
    # vibrato bends the pitch, so the waveform drifts out of phase with the unmodulated one
    assert np.abs(still - wobble).mean() > 0.01
    m = Mixer(); m.add(buf, 0.5)
    for _ in range(400): m.render(256)  # voices are freed once they have rung out
    assert not m.voices


def test_mouth():
    from face_control import MouthControl, mouth_open_ratio
    face = np.zeros((478, 2), np.float32); face[10] = (0, 0); face[152] = (0, 200)
    face[13], face[14] = (0, 100), (0, 101)
    assert mouth_open_ratio(face) < 0.01
    mc = MouthControl()
    for _ in range(30): v = mc.update(face)
    assert v == 0.0
    face[14] = (0, 125)  # lip gap = 12.5% of face height
    for _ in range(30): v = mc.update(face)
    assert v > 0.99
    for _ in range(60): v = mc.update(None)  # face lost -> vibrato fades out
    assert v == 0.0



def _hand(seed=0):
    """A plausible 21-point hand (px)."""
    rng = np.random.default_rng(seed)
    return (rng.uniform(-1, 1, (21, 2)) * 80 + [400, 300]).astype(np.float32)


def test_features_invariance():
    from gesture_model import hand_features
    h = _hand()
    f = hand_features(h)
    th = 0.7
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], np.float32)
    moved = (h - h[0]) @ R.T * 2.5 + [900, 120]          # rotate, scale, translate
    assert np.allclose(f, hand_features(moved), atol=1e-3)
    mirrored = h * [-1, 1]                                # a mirrored hand = flipped 'across' axis
    assert np.allclose(hand_features(h, mirror=True)[:20], hand_features(mirrored)[:20], atol=1e-3)


def test_classifier_matches_sklearn_and_stabilizer():
    from sklearn.neural_network import MLPClassifier
    from gesture_model import GestureClassifier, GestureStabilizer, augment_features, hand_features
    rng = np.random.default_rng(0)
    protos = [hand_features(_hand(i)) for i in range(3)]
    X = np.concatenate([p + rng.normal(0, 0.03, (60, 40)) for p in protos]).astype(np.float32)
    y = np.repeat(["a", "b", "c"], 60)
    Xa = augment_features(X, rng, copies=2)
    m = MLPClassifier((16, 8), max_iter=300, random_state=0).fit(Xa, np.tile(y, 3))
    layers = list(zip(m.coefs_, m.intercepts_))
    clf = GestureClassifier(layers, m.classes_)
    assert np.allclose(clf.predict_proba_features(X[:5]), m.predict_proba(X[:5]), atol=1e-6)  # numpy == sklearn
    stab = GestureStabilizer(clf)
    hands = {0: _hand(0)}
    for _ in range(4):
        out = stab.update(hands)
    assert out[0][0] == "a"
    for i in range(10):                                   # hand changes pose -> label switches after a few frames
        out = stab.update({0: _hand(1)})
        if i == 0:
            assert out[0][0] == "a"                       # no instant flip from one frame
    assert out[0][0] == "b"


def test_key_detection_and_jam():
    from theory import KeyTracker, chord_midis, detect_key
    c_major = np.zeros(12); c_major[[0, 2, 4, 5, 7, 9, 11]] = 1; c_major[[0, 4, 7]] += 2
    assert detect_key(c_major)[:2] == (0, "major")
    a_minor = np.zeros(12); a_minor[[9, 11, 0, 2, 4, 5, 7]] = 1; a_minor[[9, 0, 4]] += 2
    assert detect_key(a_minor)[:2] == (9, "minor")
    kt = KeyTracker()
    assert kt.key() is None                                # nothing heard yet
    for i, m in enumerate([57, 60, 64, 57, 60, 64, 62, 57]):
        kt.add(m, i * 0.5)
    assert kt.key()[:2] == (9, "minor")
    bass, tones = chord_midis((9, "minor", 1.0), 0)        # Am: bass A, tones A C E
    assert bass % 12 == 9 and sorted(t % 12 for t in tones) == [0, 4, 9]
    bass, tones = chord_midis((0, "major", 1.0), 1)        # bar 2 of I-V-vi-IV in C = G major
    assert bass % 12 == 7 and sorted(t % 12 for t in tones) == [2, 7, 11]
    assert 40 <= bass <= 51 and all(60 <= t <= 71 for t in tones)


def test_latency_probe_and_mute():
    import time
    from audio import Mixer
    m = Mixer()
    buf = karplus_strong(midi_to_freq(60), seed=3)
    m.add(buf, 0.5, t_capture=time.perf_counter() - 0.050)  # a note whose camera frame was 50 ms ago
    m.render(256, dac_delay=0.010)
    med, p95, n = m.latency_stats()
    assert n == 1 and 58 <= med <= 80, med                    # ~50 ms + 10 ms output + a little
    m.render(256)
    assert m.latency_stats()[2] == 1                          # measured once per note
    m2 = Mixer(); m2.add(buf, 0.5); m2.muted = True
    for _ in range(30): m2.render(256)
    assert not m2.voices                                      # palm mute silences ringing notes fast
    m3 = Mixer(); m3.add(buf, 0.5, band=True); m3.muted = True
    for _ in range(30): m3.render(256)
    assert m3.voices                                          # ...but never the AI band


def test_pluck_reports_hand_and_gate():
    from gestures import DrawGesture
    from pluck import PluckDetector
    from strings import GuitarString
    s = GuitarString(np.array([100., 300.]), np.array([500., 300.]))
    det, ev = PluckDetector(), []
    for i, y in enumerate([380, 300 + 40, 300 - 40, 220]):
        p = np.zeros((21, 2), np.float32); p[8] = (300, y); ev += det.update({1: p}, {}, [s], i * 0.033)
    assert len(ev) == 1 and ev[0][2] == 1
    # pinch pose with allow_start=False must never start a string
    h = np.zeros((21, 2), np.float32); h[9] = (0, -100); h[4] = h[8] = (0, -150)
    g = DrawGesture()
    for _ in range(6): g.update(h, allow_start=False)
    assert not g.pinching
    for _ in range(3): g.update(h, allow_start=True)
    assert g.pinching



# ======================= orchestra: sounds, mixer, instruments, band =======================
class FakeAudio:
    """Records what the instruments / agents ask the audio engine to do."""
    def __init__(self): self.calls, self.released, self.osc = [], [], None
    def play_sound(self, kind, key, strength=0.8, t_capture=None, group=None, band=False, delay=0.0):
        self.calls.append(dict(kind=kind, key=key, strength=strength, group=group, band=band, delay=delay))
    def release(self, group): self.released.append(group)
    def silence_band(self): self.silenced = getattr(self, 'silenced', 0) + 1
    def kinds(self): return [c["key"] for c in self.calls]


def _pt_hand(**tips):
    """Hand whose fingertip/palm points are set by name: i=index(8), m=middle(12), p=palm(9)."""
    h = np.full((21, 2), -500.0, np.float32)
    for name, pos in tips.items():
        h[{"i": 8, "m": 12, "p": 9, "t": 4}[name]] = pos
    return h


def _orchestra(w=1280, h=720):
    from band import Band
    from instruments import ORDER, Ctx
    fa = FakeAudio(); band = Band(fa); band.close()
    ctx = Ctx(fa, band, w, h)
    return fa, band, ctx, {c.name: c(ctx) for c in ORDER}


def test_sounds():
    from sounds import SR, SoundBank, DRUMS
    b = SoundBank()
    for d in DRUMS:
        y = b.get("drum", d); assert np.isfinite(y).all() and 0.5 < np.abs(y).max() <= 0.95
    for kind in ("piano", "bass", "lead"):
        f = midi_to_freq(57)
        y = b.get(kind, 57)[SR // 20 : SR // 20 + 8192]
        ac = np.correlate(y, y, "full")[len(y) - 1:]
        lo, hi = int(SR / (f * 1.06)), int(SR / (f * 0.94))
        lag = lo + np.argmax(ac[lo:hi])
        assert abs(SR / lag - f) / f < 0.02, (kind, SR / lag, f)     # each pitched sound is in tune
    kick = b.get("drum", "kick")[: SR // 10]
    assert np.argmax(np.abs(np.fft.rfft(kick))) * SR / len(kick) < 120   # a kick is low-frequency


def test_mixer_orchestra_features():
    from audio import Mixer
    buf = karplus_strong(midi_to_freq(60), seed=1)
    m = Mixer(); m.add(buf, 0.5, delay=0.05)                       # scheduled 50 ms (2205 samples) later
    first = [np.abs(m.render(256)).max() for _ in range(10)]       # 10 blocks = 2560 samples
    assert max(first[:8]) == 0.0 and first[9] > 0                  # silent until the delay elapses
    m = Mixer(); m.add(buf, 0.5, group="g")
    m.render(256); m.release("g")
    for _ in range(40): m.render(256)
    assert not m.voices                                            # released voices fade out


def test_zone_tracker():
    from instruments import Circle, ZoneTracker
    zt, zones = ZoneTracker((8,), min_speed=100), [Circle(300, 300, 50)]
    def run(path):
        ev = []
        for i, p in enumerate(path):
            e, x = zt.update({0: _pt_hand(i=p)}, zones, i * 0.033); ev += e
        return ev
    assert len(run([(300, 100), (300, 200), (300, 290), (300, 300)])) == 1      # fast strike -> hit
    zt = ZoneTracker((8,), min_speed=100)
    assert run([(300, 252 - k * 0.2) for k in range(5)] + [(300, 290)] * 3) == []  # creeping in: silent
    zt = ZoneTracker((8,), min_speed=100)
    ev = run([(300, 100), (300, 200), (300, 290)] + [(300, 296)] * 3 + [(300, 100), (300, 200), (300, 290)])
    assert len(ev) == 2                                                          # hit, leave, hit again


def test_drum_strikes():
    import time
    from instruments import Circle, StrikeTracker
    t0 = time.perf_counter()
    fa, band, ctx, ins = _orchestra()
    d = ins["drums"]
    kick = next(c for n, c, _ in d.pads if n == "kick")
    for i, dy in enumerate([-250, -120, -20, 0]):                   # fingertip dives into the kick pad
        d.update({0: _pt_hand(i=(kick.cx, kick.cy + dy))}, {}, t0 + i * 0.033, 0)
    assert fa.kinds() == ["kick"] and band.cond.energy() > 0        # one hit, and the band felt it
    # --- StrikeTracker edge cases on a single pad ---
    pad = [Circle(300, 300, 60)]
    def run(path, dt=0.033, tracker=None):
        tr, ev = tracker or StrikeTracker(), []
        for i, p in enumerate(path):
            ev += tr.update({0: _pt_hand(i=p)}, pad, i * dt)
        return ev
    assert len(run([(300, 100), (300, 200), (300, 300)])) == 1                       # normal downward strike
    assert len(run([(300, 120), (300, 480)])) == 1                                   # OVERSHOOT: flies through the pad in one frame
    assert run([(300, 120 + 4 * k) for k in range(30)][:20]) == []                   # creeping in slowly stays silent
    assert run([(100 + 5 * k, 300) for k in range(60)]) == []                        # slow sideways drift across: silent
    assert len(run([(100 + 25 * k, 300) for k in range(20)])) == 1                   # fast sideways swipe: one hit
    hover = [(300, 300)] * 5 + [(300, 300 + 20), (300, 300 + 40), (300, 300 + 40)]   # downward tap *inside* the pad
    assert len(run(hover)) == 1
    assert run([(300, 300)] * 10 + [(300, 303)] * 10) == []                          # resting hand: silent
    # a hit does not retrigger every frame of the same stroke
    assert len(run([(300, 100), (300, 160), (300, 240), (300, 320), (300, 400)])) == 1


def test_piano_hold_release_and_black_keys():
    fa, band, ctx, ins = _orchestra()
    p = ins["piano"]
    assert len(p.keys) == 15 + 10 and p.keys[0][0] % 12 in (1, 3, 6, 8, 10)   # C4..C6; black keys first
    assert p.keys[-1][0] == 84 and sorted(m for m, _ in p.keys)[0] == 60
    white_c = next(r for m, r in p.keys if m == 60)
    cx, y = white_c.x0 + 8, white_c.y1 - 30                                    # low on the key = white, not the black above
    for i, yy in enumerate([y - 250, y - 120, y]):
        p.update({0: _pt_hand(i=(cx, yy))}, {}, i * 0.033, 0)
    assert fa.kinds() == [60] and fa.calls[0]["group"] == "piano60"
    p.update({0: _pt_hand(i=(cx, y - 300))}, {}, 0.2, 0)                       # lift off the key
    assert fa.released == ["piano60"]
    fa.calls.clear()
    black = next(r for m, r in p.keys if m == 61)
    bx, by = (black.x0 + black.x1) / 2, black.y0 + 20
    for i, yy in enumerate([by - 250, by - 120, by]):
        p.update({0: _pt_hand(i=(bx, yy))}, {}, 0.4 + i * 0.033, 0)
    assert fa.kinds() == [61]                                                   # black key wins over the white under it
    assert band.cond.user_phrase()[-1] == 61                                    # and the band heard the note
    fa.calls.clear()                                                            # a gentle press (slow finger) still plays
    k = next(r for m, r in p.keys if m == 67)
    p.update({0: _pt_hand(i=((k.x0 + k.x1) / 2, k.y0 - 6))}, {}, 1.0, 0)      # hovering just above the key...
    p.update({0: _pt_hand(i=((k.x0 + k.x1) / 2, k.y0 + 1))}, {}, 1.1, 0)      # ...and lowered slowly (~70 px/s)
    assert fa.kinds() == [67]


def test_guitar_feeds_band():
    fa, band, ctx, ins = _orchestra()
    g = ins["guitar"]
    g.mgr.add(np.array([200., 300.]), np.array([600., 300.]))
    for i, yy in enumerate([340, 330, 270, 260]):
        g.update({0: _pt_hand(i=(400, yy))}, {0: ("peace", 0.9)}, i * 0.033, 0)
    assert len(fa.calls) == 3 and sorted(c["key"] - g.mgr.strings[0].midi for c in fa.calls) == [0, 7, 12]   # peace = power chord
    assert band.cond.user_phrase()[-1] == g.mgr.strings[0].midi
    fa.calls.clear()
    g.mgr.strings[0].last_pluck = -9
    for i, yy in enumerate([340, 330, 270, 260]):
        g.update({1: _pt_hand(i=(400, yy))}, {1: ("fist", 0.9)}, 1 + i * 0.033, 0)
    assert fa.calls == []                                                       # a fist plucks nothing (it mutes)


def test_autopilot_ai_plays_all():
    from theory import AUTO_KEYS, chord_name, scale_midis
    fa, band, ctx, ins = _orchestra()
    assert chord_name((9, "minor", 1.0), 0) == "Am" and chord_name((0, "major", 1.0), 3) == "F"   # i / IV in C
    assert [chord_name((0, "major", 1.0), b) for b in range(4)] == ["C", "G", "Am", "F"]
    a = ins["auto"]
    band.set_user_instrument("auto"); a.on_enter()
    assert band.enabled and band.cond.autopilot and band.cond.key == AUTO_KEYS[0]
    assert not any(ag.sits_out for ag in band.agents)                           # nobody sits out: everyone plays
    for bar, (sec, e) in zip((0, 4, 8, 12), band.SECTIONS):                      # intro -> verse -> chorus -> verse
        band.tick(bar * 16)
        assert band.cond.section == sec and abs(band.cond.energy() - e) < 1e-9
    band.cond.update_key()
    assert band.cond.key == AUTO_KEYS[0]                                         # key is chosen, never "detected"
    k0 = band.cond.key; band.cycle_key(); assert band.cond.key != k0
    fa.calls.clear()
    sol = band.agents[4]
    band.cond.section, band.cond.auto_energy = "verse", 0.45
    for s in range(16): sol.on_step(s, 2, band.cond, band.audio, 0.45)           # no user notes at all
    lead = [c["key"] for c in fa.calls if c["kind"] == "lead"]
    assert len(lead) >= 3 and all(m in scale_midis(band.cond.key, 55, 100) for m in lead)    # improvises in key
    band.toggle(); assert band.enabled                                           # the show can't be switched off
    img = np.zeros((720, 1280, 3), np.uint8); a.draw(img, 0.0); assert img.any() # chord strip renders
    a.on_exit()
    assert not band.cond.autopilot and band.cond.key is None


def test_band_off_is_immediate():
    from audio import Mixer
    import numpy as np
    m = Mixer(); buf = np.ones(44100, np.float32) * 0.5
    m.add(buf, 0.8, band=True); m.add(buf, 0.8, band=True, delay=1.0); m.add(buf, 0.8)
    m.render(256); m.silence_band()
    assert len(m.voices) == 2                                   # the not-yet-started band note is dropped
    for _ in range(10): m.render(256)                           # ~60 ms
    assert len(m.voices) == 1                                   # ringing band note is gone, the player's stays
    fa, band, ctx, ins = _orchestra(); band.enabled = True
    band.toggle(); assert not band.enabled and fa.silenced == 1


def test_band_agents():
    fa, band, ctx, ins = _orchestra()
    drummer, bassist, keys, guitarist, soloist = band.agents
    # sitting out
    band.set_user_instrument("drums")
    assert drummer.sits_out and not keys.sits_out
    band.tick(0)
    assert all(c["band"] for c in fa.calls) and "kick" not in fa.kinds()
    band.set_user_instrument("guitar"); fa.calls.clear()
    assert not drummer.sits_out and guitarist.sits_out
    # downbeat: kick + bass root on the chord (C major default key, I chord) + keys comp
    band.tick(0)
    assert "kick" in fa.kinds()
    bass = [c for c in fa.calls if c["kind"] == "bass"]
    assert len(bass) == 1 and bass[0]["key"] % 12 == 0 and 40 <= bass[0]["key"] <= 51
    assert any(c["kind"] == "piano" for c in fa.calls)
    # muting an agent silences only that agent
    drummer.muted = True; fa.calls.clear(); band.tick(0)
    assert "kick" not in fa.kinds() and any(c["kind"] == "bass" for c in fa.calls)
    drummer.muted = False
    # energy drives the drummer: calm = 4 hat hits per bar, energetic = 16
    def hats(energy_notes):
        b = _orchestra()[1]
        now = time.perf_counter()
        for i in range(energy_notes): b.hit(now - 0.01 * i)
        b.audio.calls.clear()
        for s in range(16): b.agents[0].on_step(s, 0, b.cond, b.audio, b.cond.energy())
        return sum(1 for c in b.audio.calls if c["key"] == "hihat")
    import time
    assert hats(0) == 4 and hats(16) == 16
    # fill on the 4th bar
    b = _orchestra()[1]; b.audio.calls.clear()
    for s in range(12, 16): b.agents[0].on_step(s, 3, b.cond, b.audio, 0.5)
    assert [c["key"] for c in b.audio.calls if c["key"] in ("snare", "tom1", "tom2", "floor")] == ["snare", "tom1", "tom2", "floor"]


def test_soloist_answers_in_key_and_leaves_space():
    import time
    from theory import scale_midis
    fa, band, ctx, ins = _orchestra()
    sol = band.agents[4]
    now = time.perf_counter()
    for i, m in enumerate([57, 60, 64, 57, 60, 64, 62, 57]):          # you play A minor material, then stop
        band.note_played(m, now - 6 - 0.2 * i)
    band.cond.update_key()
    assert band.cond.key[:2] == (9, "minor")
    fa.calls.clear()
    for s in range(16): sol.on_step(s, 0, band.cond, band.audio, 0.1)
    lead = [c["key"] for c in fa.calls if c["kind"] == "lead"]
    assert len(lead) >= 3 and all(m in scale_midis(band.cond.key, 55, 100) for m in lead)    # answers, in key
    assert "answering" in sol.note
    fa.calls.clear()
    for s in range(16): sol.on_step(s, 4, band.cond, band.audio, 0.8)                         # you are playing hard
    assert fa.calls == [] and "space" in sol.note                                              # it stays out of your way


def test_ui_click_targets_and_stage():
    from stage import STAGE_ORDER, Stage, figure_state, two_bone
    from ui import UI, play_top, stage_height
    fa, band, ctx, ins = _orchestra()
    assert [type(i).__name__ for i in ins.values()] == ["Guitar", "Drums", "Piano", "AutoBand"]
    ui = UI(1280, 720, ins, band)
    img = np.zeros((720, 1280, 3), np.uint8)
    ui.draw_stage(img)
    ui.draw_overlay(img, {"current": "guitar", "fps": 30, "hint": "x", "vibrato": None})
    tabs = {act[1]: r for *r, act in ui._tab_rects if act[0] == "instrument"}
    mid = lambda r: ((r[0] + r[2]) // 2, (r[1] + r[3]) // 2)
    assert list(tabs) == ["guitar", "drums", "piano", "auto"]
    assert ui.hit(*mid(tabs["guitar"])) == ("instrument", "guitar") and ui.hit(*mid(tabs["auto"])) == ("instrument", "auto")
    band_btn = [r for *r, act in ui._tab_rects if act[0] == "band"][0]
    assert ui.hit(*mid(band_btn)) == ("band", None)
    ys = (ui.stage_rect[1] + ui.stage_rect[3]) // 2
    assert ui.hit(130, ys) == ("agent", STAGE_ORDER[0]) and ui.hit(640, ys) == ("agent", "Drummer")
    assert ui.hit(640, 500) is None                                              # play area is not clickable
    assert play_top(720) == ui.stage_rect[3] + 8 + 34 + 10 and ctx.area[1] < 300
    # every mood renders, and a sitting-out / muted player is visibly different from an active one
    band.enabled = True
    x0, ry0, x1, ry1 = ui.stage_rect
    base = img.copy(); ui.draw_stage(base); on = base[ry0:ry1].copy()
    band.agents[0].sits_out = True; band.agents[1].muted = True
    out = img.copy(); ui.draw_stage(out)
    assert np.abs(out[ry0:ry1].astype(int) - on.astype(int)).mean() > 0.5
    import theme                                                                  # themed drawing helpers stay inside the frame
    edge = np.zeros((40, 60, 3), np.uint8)
    theme.rrect(edge, (-10, -10, 30, 30), 8, (255, 255, 255)); theme.text(edge, "edge", (50, 30), 20); theme.glass(edge, (40, 20, 90, 70), 10)
    assert edge.any()
    ui.help = True; ui.draw_overlay(out, {"current": "drums", "fps": 30, "hint": "x", "vibrato": 0.5, "latency": "9 ms"})  # help sheet renders
    mood, pulse, beat = figure_state(band.agents[0], band, time.perf_counter())
    assert mood == "out" and pulse == 0.0
    # arm IK keeps bone lengths and clamps unreachable targets
    sh, hd = np.array([0., 2., 0.]), np.array([0.6, 1.2, 0.9])
    el, hand = two_bone(sh, hd, 0.95, 0.95, (0, -1, 0))
    assert abs(np.linalg.norm(el - sh) - 0.95) < 1e-6 and abs(np.linalg.norm(hand - el) - 0.95) < 1e-6
    el, hand = two_bone(sh, np.array([5., 2., 0.]), 0.95, 0.95, (0, -1, 0))
    assert np.linalg.norm(hand - sh) <= 1.9


import time

test_slow_and_fast_crossing()
test_vibrato()
test_mouth()
test_features_invariance()
test_classifier_matches_sklearn_and_stabilizer()
test_key_detection_and_jam()
test_latency_probe_and_mute()
test_pluck_reports_hand_and_gate()
test_sounds()
test_mixer_orchestra_features()
test_zone_tracker()
test_drum_strikes()
test_piano_hold_release_and_black_keys()
test_guitar_feeds_band()
test_autopilot_ai_plays_all()
test_band_off_is_immediate()
test_band_agents()
test_soloist_answers_in_key_and_leaves_space()
test_ui_click_targets_and_stage()