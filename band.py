"""The AI band: five agents that listen to you and play along.

A Conductor holds the shared state every agent perceives (key, tempo, how energetic your playing is,
your last phrase). Each Agent then decides for itself what to play on every 16th-note step:

    Drummer  - groove density follows your energy, fills at the end of every 4th bar
    Bassist  - root / fifth / octave patterns that follow the chord
    Keys     - piano comping on the chord (sparse when you are calm, syncopated when you push)
    Guitarist- arpeggios when calm, strummed chords when energetic
    Soloist  - leaves space while you play; when you stop, answers with a phrase built from YOUR notes

The agent that covers the instrument you are playing sits out. Click an agent to mute it.
"""
import random
import threading
import time
from collections import deque

from theory import AUTO_KEYS, KeyTracker, NAMES, chord_midis, scale_midis, snap_to_scale

STEPS_PER_BAR = 16
DEFAULT_KEY = (0, "major", 0.0)  # used for the harmony agents until a key is detected


class Conductor:
    """Shared blackboard: what the band hears."""

    def __init__(self):
        self.tracker = KeyTracker()
        self.key = None            # detected key, or None
        self.bpm = 100
        self.onsets = deque()      # timestamps of your recent notes / hits
        self.phrase = deque(maxlen=8)  # (midi, time) of your recent pitched notes
        self.last_note_t = -1e9
        self.autopilot = False     # 'AI plays all': the band runs the show with no player
        self.auto_energy = 0.0
        self.section = ""
        self.lock = threading.Lock()

    def note(self, midi, now=None):
        now = time.perf_counter() if now is None else now
        with self.lock:
            self.tracker.add(midi, now)
            self.onsets.append(now)
            self.phrase.append((midi, now))
            self.last_note_t = now

    def hit(self, now=None):
        with self.lock:
            self.onsets.append(time.perf_counter() if now is None else now)

    def energy(self, now=None):
        """0..1 from how many notes/hits you played in the last 4 s (4 per second = full)."""
        if self.autopilot:
            return self.auto_energy
        now = time.perf_counter() if now is None else now
        with self.lock:
            while self.onsets and now - self.onsets[0] > 4.0:
                self.onsets.popleft()
            return min(1.0, len(self.onsets) / 16.0)

    def update_key(self):
        if self.autopilot:
            return  # the key is chosen, not detected
        with self.lock:
            self.key = self.tracker.key(self.key)

    @property
    def eff_key(self):
        return self.key or DEFAULT_KEY

    def user_phrase(self):
        with self.lock:
            return [m for m, _ in self.phrase]


class Agent:
    name = "Agent"
    role = ""
    color = (200, 200, 200)  # BGR, used by the UI
    covers = ()              # instruments you play that make this agent sit out

    def __init__(self, seed=0):
        self.muted = False
        self.sits_out = False
        self.note = "waiting"        # what it is doing, shown in the UI
        self.last_play_t = -1e9
        self.hits = 0                # notes played so far (drives left/right arm alternation)
        self.last_key = None         # last note / drum played (drives instrument flashes)
        self.rng = random.Random(seed)

    @property
    def active(self):
        return not (self.muted or self.sits_out)

    def play(self, audio, kind, key, strength, delay=0.0):
        audio.play_sound(kind, key, min(max(strength, 0.0), 1.0), band=True, delay=delay)
        self.last_play_t = time.perf_counter()
        self.hits += 1
        self.last_key = key

    def on_step(self, step, bar, cond, audio, energy):
        raise NotImplementedError


def level_of(energy):
    return 0 if energy < 0.2 else 1 if energy < 0.6 else 2


class Drummer(Agent):
    name, role, color, covers = "Drummer", "drums", (80, 80, 255), ("drums",)
    GROOVES = [  # level -> drum -> steps (16 per bar)
        {"kick": {0, 8}, "snare": {12}, "hihat": {0, 4, 8, 12}},
        {"kick": {0, 8}, "snare": {4, 12}, "hihat": set(range(0, 16, 2))},
        {"kick": {0, 6, 8, 10}, "snare": {4, 12}, "hihat": set(range(16))},
    ]
    FILL = {12: "snare", 13: "tom1", 14: "tom2", 15: "floor"}

    def on_step(self, step, bar, cond, audio, energy):
        lvl = level_of(energy)
        g = self.GROOVES[lvl]
        vel = 0.3 + 0.5 * energy
        fill = bar % 4 == 3 and energy > 0.2
        self.note = f"{['ambient', 'rock', 'driving'][lvl]} groove" + (" + fill" if fill else "")
        if fill and step in self.FILL:
            self.play(audio, "drum", self.FILL[step], vel + 0.1)
            return
        if step == 0 and bar % 4 == 0 and lvl == 2:
            self.play(audio, "drum", "crash", vel)
        for drum, steps in g.items():
            if step in steps:
                accent = 0.12 if (drum == "hihat" and step % 4 == 0) else (-0.12 if drum == "hihat" and lvl == 2 and step % 2 else 0)
                self.play(audio, "drum", drum, vel + accent - (0.1 if drum == "hihat" else 0))


class Bassist(Agent):
    name, role, color, covers = "Bassist", "bass", (255, 160, 60), ()
    PATTERNS = [  # level -> step -> 'r' root, '5' fifth, 'o' octave
        {0: "r"},
        {0: "r", 6: "r", 8: "5", 14: "o"},
        {0: "r", 2: "r", 4: "o", 6: "r", 8: "5", 10: "5", 12: "o", 14: "5"},
    ]

    def on_step(self, step, bar, cond, audio, energy):
        lvl = level_of(energy)
        self.note = ["root notes", "root-fifth groove", "driving eighths"][lvl]
        deg = self.PATTERNS[lvl].get(step)
        if deg:
            bass, _ = chord_midis(cond.eff_key, bar)
            self.play(audio, "bass", bass + {"r": 0, "5": 7, "o": 12}[deg], 0.55 + 0.3 * energy)


class Keys(Agent):
    name, role, color, covers = "Keys", "piano", (120, 220, 120), ("piano",)
    STABS = [{0}, {0, 10}, {0, 6, 10, 14}]

    def on_step(self, step, bar, cond, audio, energy):
        lvl = level_of(energy)
        self.note = ["sustained chords", "comping", "syncopated stabs"][lvl]
        if step in self.STABS[lvl]:
            _, tones = chord_midis(cond.eff_key, bar)
            for i, m in enumerate(tones + [tones[0] + 12]):
                self.play(audio, "piano", m, 0.35 + 0.35 * energy, delay=i * 0.006)  # slight roll


class Guitarist(Agent):
    name, role, color, covers = "Guitarist", "guitar", (60, 200, 255), ("guitar",)
    ARP = {2: 0, 6: 1, 10: 2, 14: 1}                       # calm: picked chord tones
    STRUM = [None, {0, 6, 8, 14}, {0, 2, 6, 8, 10, 14}]   # level -> strum steps

    def on_step(self, step, bar, cond, audio, energy):
        lvl = level_of(energy)
        bass, _ = chord_midis(cond.eff_key, bar)
        r = 52 + (bass - 52) % 12
        _, tones = chord_midis(cond.eff_key, bar)
        third = (tones[1] - tones[0]) % 12
        chord = [r, r + 7, r + 12, r + 12 + third, r + 19]
        if lvl == 0:
            self.note = "picking arpeggio"
            if step in self.ARP:
                self.play(audio, "guitar", chord[self.ARP[step] + 1], 0.3)
        elif step in self.STRUM[lvl]:
            up = (step % 4) == 2
            self.note = "strumming " + ("up" if up else "down")
            order = chord[::-1] if up else chord
            for i, m in enumerate(order):
                self.play(audio, "guitar", m, (0.28 if up else 0.4) + 0.25 * energy, delay=i * 0.012)


class Soloist(Agent):
    name, role, color, covers = "Soloist", "lead", (255, 120, 220), ()
    RHYTHM = [0, 4, 8, 12]

    def __init__(self, seed=0):
        super().__init__(seed)
        self.plan = {}
        self.cooldown_until_bar = 0

    def make_phrase(self, cond):
        key = cond.eff_key
        user = cond.user_phrase()
        root = 72 + (key[0] - 72) % 12
        if len(user) >= 3:  # answer with the shape (intervals) of what you just played, re-rooted and in key
            user = user[-4:]
            base, notes = user[0], []
            for m in user:
                notes.append(snap_to_scale(root + (m - base), key, 64, 96))
            self.note = "answering you: " + " ".join(NAMES[m % 12] for m in notes)
        else:  # no material yet: a motif built from scale degrees
            scale = scale_midis(key, root, root + 12)
            notes = [scale[i] for i in (0, 2, 4, 2)]
            self.note = "improvising a motif"
        steps = self.RHYTHM[: len(notes)]
        return dict(zip(steps, notes))

    MOTIFS = [(0, 2, 4, 2), (4, 2, 0, 2), (0, 4, 5, 4), (2, 4, 2, 0)]
    RHYTHMS = [(0, 4, 8, 12), (0, 3, 6, 8), (0, 4, 6, 10)]

    def auto_phrase(self, cond):
        """Hands-free mode: improvise a motif from the scale (no player to answer)."""
        key = cond.eff_key
        root = 72 + (key[0] - 72) % 12
        scale = scale_midis(key, root, root + 14)
        degs = self.rng.choice(self.MOTIFS)
        notes = [scale[min(d, len(scale) - 1)] for d in degs]
        self.note = "improvising: " + " ".join(NAMES[m % 12] for m in notes)
        return dict(zip(self.rng.choice(self.RHYTHMS), notes))

    def on_step(self, step, bar, cond, audio, energy):
        now = time.perf_counter()
        if step == 0:
            if cond.autopilot:
                if bar % 2 == 0 and cond.section != "intro":
                    self.plan = self.auto_phrase(cond)
                else:
                    self.plan = {}
                    self.note = "waiting for the verse" if cond.section == "intro" else "letting it breathe"
            else:
                quiet = now - cond.last_note_t > 1.5
                if cond.key is not None and quiet and energy < 0.45 and bar >= self.cooldown_until_bar:
                    self.plan = self.make_phrase(cond)
                    self.cooldown_until_bar = bar + 2  # answer, then leave room
                else:
                    self.plan = {}
                    if energy >= 0.45:
                        self.note = "leaving space for you"
                    elif cond.key is None:
                        self.note = "listening for your key"
                    elif not quiet:
                        self.note = "listening..."
        if step in self.plan:
            self.play(audio, "lead", self.plan[step], 0.55)


class Band:
    """Sequencer thread running the agents on a 16th-note grid, locked to one clock."""

    def __init__(self, audio):
        self.audio = audio
        self.cond = Conductor()
        self.agents = [Drummer(1), Bassist(2), Keys(3), Guitarist(4), Soloist(5)]
        self.enabled = False
        self._stop = False
        self._step = 0
        self._pos = (0, 0)
        self.auto_key_idx = 0
        threading.Thread(target=self._loop, daemon=True).start()

    @property
    def bpm(self):
        return self.cond.bpm

    def change_tempo(self, delta):
        self.cond.bpm = int(min(max(self.cond.bpm + delta, 60), 180))

    def toggle(self):
        if self.cond.autopilot:
            return  # in "AI plays all" the band can't be switched off (it is the show)
        self.enabled = not self.enabled
        if self.enabled:
            self._step = 0  # start on the downbeat
        else:
            for a in self.agents:
                a.last_play_t = -1e9
            self.audio.silence_band()  # cut the ringing tails right now

    SECTIONS = [("intro", 0.15), ("verse", 0.45), ("chorus", 0.85), ("verse", 0.45)]  # 4 bars each

    def set_autopilot(self, on):
        """'AI plays all': the band picks the key, builds intro -> verse -> chorus on its own and nobody sits out."""
        self.cond.autopilot = on
        if on:
            self.cond.key = AUTO_KEYS[self.auto_key_idx]
            if not self.enabled:
                self._step = 0
            self.enabled = True
            for a in self.agents:
                a.sits_out = False
        else:
            self.cond.key = None
            self.cond.section = ""

    def cycle_key(self):
        self.auto_key_idx = (self.auto_key_idx + 1) % len(AUTO_KEYS)
        if self.cond.autopilot:
            self.cond.key = AUTO_KEYS[self.auto_key_idx]

    @property
    def position(self):
        """(bar, 16th-step) of the step that just played."""
        return self._pos

    def set_user_instrument(self, name):
        for a in self.agents:
            a.sits_out = name in a.covers and not self.cond.autopilot

    def note_played(self, midi, now=None):
        self.cond.note(midi, now)

    def hit(self, now=None):
        self.cond.hit(now)

    def status(self):
        k = self.cond.key
        key = f"{NAMES[k[0]]} {k[1]}" if k else "no key yet (C major)"
        if self.cond.autopilot and self.cond.section:
            key += f"  |  {self.cond.section}"
        return key, self.cond.bpm

    def tick(self, step):
        """Run one 16th-note step for every active agent (also callable directly, e.g. from tests)."""
        bar = step // STEPS_PER_BAR
        s = step % STEPS_PER_BAR
        self._pos = (bar, s)
        if s == 0:
            if self.cond.autopilot:
                self.cond.section, self.cond.auto_energy = self.SECTIONS[(bar // 4) % 4]
            self.cond.update_key()
        e = self.cond.energy()
        for a in self.agents:
            if a.active:
                a.on_step(s, bar, self.cond, self.audio, e)

    def _loop(self):
        nxt = time.perf_counter()
        while not self._stop:
            now = time.perf_counter()
            if now < nxt:
                time.sleep(min(nxt - now, 0.003))
                continue
            nxt += 15.0 / self.cond.bpm  # one 16th note
            if now - nxt > 1.0:
                nxt = now
            if self.enabled:
                self.tick(self._step)
                self._step += 1

    def close(self):
        self._stop = True
