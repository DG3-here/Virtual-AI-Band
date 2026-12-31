# 🎼 AI Virtual Orchestra — play virtual instruments with your hands, jam with a band of 5 AI agents

**🌐 Showcase site: https://ai-virtual-orchestra.vercel.app**  ·  the site lives in [`site/`](site/) (static, deployed with `vercel.json`).

A real-time computer-vision instrument. Your webcam tracks **every finger of both hands** and **your face**. Pick an instrument — **guitar, drums or piano** — see it drawn on top of the camera image and play it in mid-air — or choose **AI plays all** and just watch. Switch on the **AI Band** and **five cute 3D buddies appear on a compact stage above you** (drummer, bassist, keys, guitarist, soloist): they **listen to you, work out your key and energy, and play along on their own instruments**. Open your mouth for vibrato; train your own hand-pose model to change playing technique.

No special hardware, no audio samples — every sound is synthesized live — and everything runs on-device on the CPU.

<!-- Add a demo GIF here:  ![demo](docs/demo.gif) -->

---

## Table of contents
1. [What it does](#what-it-does)
2. [Quick start](#quick-start)
3. [The instruments](#the-instruments)
4. [The AI band](#the-ai-band)
5. [Train your own gesture model](#train-your-own-gesture-model)
6. [Controls](#controls)
7. [How it works — the big picture](#how-it-works--the-big-picture)
8. [Models used](#models-used)
9. [Tech stack](#tech-stack)
10. [Project structure — every file](#project-structure--every-file)
11. [Algorithms in detail](#algorithms-in-detail)
12. [Measured results](#measured-results)
13. [Tuning constants](#tuning-constants)
14. [Testing](#testing)
15. [Limitations and roadmap](#limitations-and-roadmap)
16. [Credits](#credits)

---

## What it does

| Feature | How you use it |
|---|---|
| **4 virtual instruments** | Guitar, drums and a full piano keyboard — drawn over the live camera image, played with your fingertips — plus a hands-free **AI plays all** mode. Switch with `1`–`4` or click a tab |
| **Full hand tracking** | 21 landmarks per hand (all fingers + thumb), both hands, one color per finger |
| **Face tracking** | 478-point face mesh overlay |
| **🎶 AI Band — 5 3D robot musicians** | Press `B`. A row of robots performs on a stage above you — each plays its own instrument, striking, strumming and nodding in time with the notes it is really playing. They share a "conductor" that tracks your key, tempo and energy, adapt to how hard you play, and the Soloist **answers your phrases** in your key. The robot that covers your instrument sits out; click a robot to mute it |
| **🧠 Learned hand poses** | A small neural network **you train** recognises 5 poses. On guitar: ✌ power chord, ☝ octave up, ✊ palm-mute; it also blocks accidental strings |
| **😮 Face-controlled vibrato** | Open your mouth → vibrato on whatever you play (the band is not affected) |
| **⏱ Live latency read-out** | Measured tracking-to-sound latency (median and p95) |

---

## Quick start

Developed and tested on macOS with Python 3.12 (3.11 should also work; I did not try newer versions).

```bash
git clone <your-repo-url>
cd <repo-folder>

python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python main.py
```

- The two MediaPipe model files (~11 MB) are **downloaded automatically** into `models/` on first run.
- macOS asks for **camera permission** for your terminal / IDE — allow it, then re-run.
- Startup takes ~1.2 s while all sounds are synthesized and cached.
- The gesture model is optional; without it every hand counts as "open" and everything else still works.

---

## The instruments

The instrument you pick is drawn over the camera image, below the band's stage.

| # | Instrument | Layout | How you play it | Sound |
|---|---|---|---|---|
| 1 | **Guitar** | Strings you draw yourself | Pinch thumb + index, drag, release = string; swipe a fingertip across it. Longer string = lower note | Karplus–Strong plucked string |
| 2 | **Drums** | 8 pads: kick, snare, hi-hat, tom 1, tom 2, floor tom, crash, ride | Strike a pad with any fingertip or fist. Faster strike = louder. **Overshooting the pad is fine** | Synthesized: pitch-swept sine kick, noise+tone snare, filtered-noise cymbals |
| 3 | **Piano** | A full keyboard, **C4–C6: 15 white + 10 black keys**, edge to edge, every key labelled | Press with fingertips — a gentle press works; **hold to sustain, lift to release**; chords with several fingers; keys under your fingers light up so you can aim | Additive synthesis: 10 inharmonic partials, per-partial decay, chorus, hammer thump |
| 4 | **AI plays all** | Chord strip (current chord highlighted, beat dots) | Nothing — you watch. The band picks the key (`K` cycles it), builds *intro → verse → chorus → verse* in 4-bar sections and the Soloist improvises on its own. Nobody sits out | The five agents' own sounds |

**Who plays what is your choice:** pick an instrument and the buddy that covers it sits out while the other four back you; press `B` to play solo with the band off; or pick **AI plays all** and hand the whole arrangement to the band.

**How drum hits are detected** (`StrikeTracker`): the app tests the *whole path* your fingertip travelled since the last frame against each pad, not just where it ended up — so a fast strike that flies past the pad still lands. A tap that stays inside the pad counts too (a sharp downward speed-up). Slow drifting across the kit stays silent, a downward entry needs little speed, a sideways swipe needs a lot, and pads have a small forgiving margin.

---

## The AI band

Five agents play on a shared 16th-note clock (default 100 BPM, `-`/`=` change it). They are autonomous agents in the classic sense: each one **perceives** a shared state and **decides** for itself what to play — no pre-recorded loops.

| Agent | Role | What it decides |
|---|---|---|
| 🥁 **Drummer** | Drums | Groove density from your energy (ambient → rock → driving); crash at the top of every 4th bar when you push; a tom fill at the end of every 4th bar |
| 🎸 **Bassist** | Bass | Root notes when calm, root–fifth groove, then driving eighths — always on the current chord |
| 🎹 **Keys** | Piano | Sustained chords → comping → syncopated stabs, rolled slightly like a real hand |
| 🎸 **Guitarist** | Guitar | Picked arpeggio when calm, down/up strumming (12 ms between strings) when energetic |
| ✨ **Soloist** | Lead | Stays silent while you play; **when you stop it answers with a phrase built from the shape of what you just played**, re-rooted and snapped to your key; then leaves two bars of room |

**What they all hear** (the `Conductor`, a shared blackboard): your **key** (detected from the notes you play with the Krumhansl–Schmuckler algorithm, with hysteresis so it doesn't flap), your **energy** (notes/hits per second over the last 4 s), your **last phrase**, and the **tempo**. The chord progression is I–V–vi–IV in major keys and i–VI–III–VII in minor keys, and until a key is detected the harmony agents use C major.

**Smart sit-out:** the agent that covers your instrument stops — playing drums sits the Drummer out, piano the Keys player, guitar the Guitarist (the Bassist and Soloist never sit out). Its robot turns grey and says *YOU PLAY THIS*. Click any robot to mute or unmute it yourself.

### The stage — cute 3D band buddies

The band is drawn by a small **software 3D engine** written for this project (`stage.py`, NumPy + OpenCV, no 3D library): models are built from spheres, capsules, boxes, discs and drums; each figure is rotated toward the centre of the stage, projected with perspective, shaded with a light source and painter's-algorithm depth-sorted. Arms are posed with **two-bone inverse kinematics**, so a hand reaches exactly the pad, key or string it is playing.

The chibi buddies (big glossy eyes, blush, role accessories: headband, spiky hair, beanie, bow, crown) animate from what their agent is *actually* playing: arms alternate on every note, the drummer's sticks hit the right drum and that drum flashes, the bassist's fretting hand slides, the head nods on each note and the antenna glows. Spotlights match each agent's colour. A robot that sits out or is muted turns grey and translucent.

> Honest note: the agents are rule-based music logic over a shared state, not neural networks or LLMs. The learned component in this project is the gesture classifier. The agent design makes it easy to swap any agent for a learned model.

---

## Train your own gesture model

A complete, small ML workflow: **collect → train → evaluate → deploy**.

```bash
python collect_gestures.py     # 1. record labelled poses from your webcam
python train_gestures.py       # 2. train, evaluate on held-out recordings, export
python main.py                 # 3. the app loads assets/gesture_mlp.npz automatically
```

**Collecting** — keys `1`–`5` start/stop recording `open`, `fist`, `point`, `peace`, `pinch`. Use either hand, move around, tilt, change distance. Record each pose in **at least 2 separate bursts** (~10 s each is plenty); every burst is one *segment*.

**Training** prints per-class precision / recall and a confusion matrix and writes `assets/gesture_report.md`. Evaluation is **GroupKFold over recording segments**: neighbouring video frames are nearly identical, so a random split would leak and over-report accuracy; here every test fold is whole recordings the model never saw.

<!-- After you train, paste the accuracy line and confusion matrix from assets/gesture_report.md here. -->

On the **guitar** the plucking hand's pose is the technique: ✌ peace = power chord, ☝ point = octave up, ✊ fist = palm-mute. With a `pinch` class in the model, a string can only start when the hand's stable pose is a pinch (`G` toggles this gate).

---

## Controls

| Action | Gesture / key |
|---|---|
| Switch instrument | `1`–`4`, `Tab`, or click a tab |
| AI band on / off | `B` or click **AI BAND** |
| Band tempo | `-` / `=` (−5 / +5 BPM, 60–180) |
| Mute one agent | Click its robot |
| Vibrato | Open your mouth (`V` toggles it) |
| Clear / undo / scale | `C` / `U` / `S` (guitar strings and scale) |
| Face mesh | `F` |
| Learned pinch gate | `G` |
| Help overlay | `H` (shown automatically for the first 12 s) |
| Quit | `Q` |

---

## How it works — the big picture

### 1. End-to-end pipeline

```mermaid
flowchart LR
    CAM["Webcam<br/>1280x720"] --> FLIP["Mirror flip"]
    FLIP --> SMALL["Downscale to 640 px<br/>for inference"]
    SMALL --> HAND["MediaPipe HandLandmarker<br/>2 hands x 21 landmarks"]
    SMALL --> FACE["MediaPipe FaceLandmarker<br/>478 landmarks, every 3rd frame"]

    HAND --> TRACK["Hand ID matching<br/>+ One-Euro smoothing<br/>+ dropout hold"]
    FACE --> FSMOOTH["One-Euro smoothing"]
    TRACK --> POSE["Pose classifier (own MLP)<br/>+ temporal stabilizer"]

    TRACK --> INST["Current instrument<br/>guitar / drums<br/>piano / AI plays all"]
    POSE --> INST
    INST -->|"notes, drum hits"| AUDIO["Mixer<br/>sample voices + oscillator"]
    INST -->|"pitch, hits: key + energy"| COND["Conductor<br/>key, tempo, energy, phrase"]
    COND --> AGENTS["5 AI agents<br/>drums, bass, keys, guitar, solo"]
    AGENTS -->|"band voices"| AUDIO

    FSMOOTH --> MOUTH["Mouth-open ratio"]
    MOUTH -->|"vibrato 0..1"| AUDIO
    POSE -->|"fist = palm mute"| AUDIO

    AUDIO --> SPK["Speakers<br/>44.1 kHz, 256-sample blocks"]
    AUDIO -.->|"latency probe"| UI
    TRACK --> REND["OpenCV overlay"]
    INST --> REND
    AGENTS --> STAGE["3D stage:<br/>robot musicians"]
    STAGE --> REND
    AGENTS -.-> UI["Tabs, hint, help<br/>mouse + keyboard"]
    REND --> UI
```

### 2. Instrument layer

Every instrument implements the same small interface (`update`, `draw`, `clear`, `undo`, `cycle`, `on_exit`) and owns its layout and hit logic, so adding a new instrument means writing one class.

```mermaid
flowchart TB
    subgraph Shared["Shared building blocks"]
        ST["StrikeTracker<br/>swept path vs pad, downward onset,<br/>speed rules, cooldown"]
        ZT["ZoneTracker<br/>enter / exit + speed threshold<br/>+ hysteresis"]
        PD["PluckDetector<br/>string side-crossing"]
        DG["DrawGesture<br/>pinch state machine"]
    end
    D["Drums<br/>8 circular pads"] --> ST
    P["Piano<br/>25 keys, black keys on top<br/>hold / release"] --> ZT
    G["Guitar<br/>user-drawn strings + pose technique"] --> PD
    G --> DG
    T["AI plays all<br/>no input - starts band autopilot"]
    ST --> OUT["audio.play_sound / release<br/>+ conductor.note_played / hit"]
    ZT --> OUT
    PD --> OUT
    T --> OUT
```

### 3. The AI band — shared-state agent architecture

```mermaid
flowchart LR
    U["You play<br/>any instrument"] -->|"MIDI note or hit"| C
    subgraph C["Conductor - shared blackboard"]
        K["Key tracker<br/>Krumhansl-Schmuckler<br/>12 s memory"]
        E["Energy<br/>onsets in last 4 s"]
        PH["Your last phrase"]
        T["Tempo + bar clock"]
    end
    C --> DR["Drummer"]
    C --> BA["Bassist"]
    C --> KE["Keys"]
    C --> GU["Guitarist"]
    C --> SO["Soloist<br/>answers your phrase"]
    UI["Your instrument choice<br/>click-to-mute"] -->|"sit out / mute"| DR
    UI --> BA
    UI --> KE
    UI --> GU
    UI --> SO
    DR --> A["Mixer - band voices<br/>quieter, not palm-muted,<br/>no vibrato"]
    BA --> A
    KE --> A
    GU --> A
    SO --> A
```

### 4. Threading model (why it feels smooth)

```mermaid
flowchart TB
    subgraph T1["Camera thread"]
        C1["cap.read()"] --> C2["flip, timestamp"] --> C3["store latest frame only<br/>older frames are dropped"]
    end
    subgraph T2["Tracking thread"]
        K1["take newest frame"] --> K2["hand model"] --> K3["face model every 3rd frame"] --> K4["smooth + assign hand IDs"] --> K5["publish Result:<br/>frame + hands + face"]
    end
    subgraph T3["Main thread"]
        M1["read newest Result"] --> M2["pose, instrument logic,<br/>mouse + keys"] --> M3["draw overlay and show"]
    end
    subgraph T4["Audio thread - sounddevice callback"]
        A1["mix voices"] --> A2["vibrato, mute, release"] --> A3["write 256 samples"]
    end
    subgraph T5["Band thread"]
        J1["16th-note clock"] --> J2["each active agent<br/>decides and plays"]
    end
    C3 -.-> K1
    K5 -.-> M1
    M2 -- "voices, vibrato, mute" --> A1
    M2 -- "notes you played" --> J2
    J2 -- "band voices, with sample-accurate delays" --> A1
```

The frame that is shown is the exact frame the landmarks were computed on, so the skeleton never drifts off your hand.

### 5. ML lifecycle of the gesture model

```mermaid
flowchart LR
    A["collect_gestures.py<br/>webcam + hand tracker"] -->|"hand_features()"| B[("data/gestures.csv<br/>label, segment, 40 features")]
    B --> C["train_gestures.py"]
    C --> D["Augment:<br/>mirror, rotate, noise"]
    D --> E["GroupKFold by segment<br/>held-out recordings"]
    E --> F["Report: accuracy,<br/>confusion matrix"]
    D --> G["Final fit on all data"]
    G --> H[("assets/gesture_mlp.npz<br/>weights only")]
    H --> I["main.py: NumPy forward pass<br/>0.02 ms per hand"]
    I --> J["Stabilizer"] --> K["Music control"]
```

### 6. Drawing a guitar string

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Arming: pinch ratio below 0.25 and pose gate allows
    Arming --> Idle: pinch lost before 2 frames
    Arming --> Drawing: held 2 frames - anchor p1
    Drawing --> Drawing: update p2 each frame
    Drawing --> Cooldown: pinch ratio above 0.40 - create string p1 to p2
    Cooldown --> Idle: 4 frames
```

### 7. Plucking a guitar string

```mermaid
flowchart TD
    A["For each hand, each of 5 fingertips"] --> B["For each string:<br/>signed distance from fingertip to string line"]
    B --> C{"Side changed vs. last frame?<br/>6 px dead-band"}
    C -- no --> Z["nothing"]
    C -- yes --> D{"Crossing point inside the<br/>string span +/- 14 px?"}
    D -- no --> Z
    D -- yes --> E{"Hand not drawing and<br/>string cooled down 80 ms?"}
    E -- no --> Z
    E -- yes --> F["strength = 0.25 + 0.75 x speed / 2200 px/s"]
    F --> G{"Plucking hand pose?"}
    G -- fist --> Z
    G -- "peace / point / open" --> H["Play voicing + start vibration animation"]
```

---

## Models used

| Model | Task | Output | Size | Notes |
|---|---|---|---|---|
| `hand_landmarker.task` (float16) — **Google MediaPipe**, pre-trained | `HandLandmarker`: palm detector + hand-landmark regressor | 21 3-D landmarks per hand + handedness, up to 2 hands | ~7.8 MB | Every frame in `VIDEO` mode. Confidence thresholds 0.4 |
| `face_landmarker.task` (float16) — **Google MediaPipe**, pre-trained | `FaceLandmarker`: face detector + face-mesh regressor | 478 3-D landmarks (468 mesh + 10 iris), 1 face | ~3.8 MB | Every 3rd frame; smoothed and reused in between |
| `gesture_mlp.npz` — **trained by you**, this repo | Hand-pose classification on top of the landmarks | Probabilities over 5 poses | a few KB | 40 features → 64 → 32 → 5 (ReLU, softmax). Trained with scikit-learn, executed in plain NumPy |

The MediaPipe files are downloaded from `https://storage.googleapis.com/mediapipe-models/` by [`tracking.py`](tracking.py). Everything runs locally; nothing is sent anywhere after that download.

Landmark indices used — hand: `0` wrist, `4/8/12/16/20` fingertips, `9` middle-finger base (hand-size reference and "palm" probe). Face: `13` / `14` inner lips, `10` forehead, `152` chin, plus the tessellation for the mesh.

---

## Tech stack

| Tool | Version tested | Role |
|---|---|---|
| Python | 3.12 | Language |
| MediaPipe | 1.5.0 | Pre-trained hand and face landmark models |
| OpenCV (`opencv-python`) | 5.1 | Camera capture, drawing, the window, mouse input |
| NumPy | 2.6 | Landmark math, filters, all sound synthesis, mixing, classifier inference |
| sounddevice (PortAudio) | 0.5.6 | Low-latency real-time audio output |
| scikit-learn | 1.10 | **Training only** (`train_gestures.py`) |

No audio sample files, no GPU required.

---

## Project structure — every file

```
.
├── main.py              # entry point: main loop, instrument switching, mouse + keys
├── tracking.py          # camera + tracking threads, MediaPipe models, One-Euro filter, hand IDs
├── instruments.py       # Guitar, Drums, Piano, AutoBand + StrikeTracker / ZoneTracker + hit zones
├── stage.py             # the 3D band stage: software 3D engine + 5 animated chibi band buddies
├── band.py              # Conductor (shared state) + 5 agents + sequencer thread
├── theory.py            # key finding, chord progressions, scales
├── sounds.py            # all synthesis: drums, piano, bass, lead, Karplus-Strong + SoundBank
├── audio.py             # Mixer (groups, release, delay, oscillator, vibrato, mute) + AudioEngine
├── ui.py                # tabs, stage layout, hint strip, help overlay, click targets
├── render.py            # hand skeleton, face mesh, string drawing
├── gesture_model.py     # pose features, augmentation, numpy MLP inference, stabilizer
├── collect_gestures.py  # tool: record labelled pose data
├── train_gestures.py    # tool: train + grouped cross-validation + export
├── gestures.py          # pinch detection + draw-a-string state machine
├── strings.py           # strings, scales, length -> pitch mapping, vibration
├── pluck.py             # fingertip-vs-string crossing detection
├── face_control.py      # mouth-open ratio -> vibrato amount
├── benchmark.py         # simulated pluck-detection benchmark
├── test_core.py         # headless tests (no camera or speakers needed)
├── requirements.txt
├── assets/              # gesture_mlp.npz (trained model) + gesture_report.md
├── data/                # gestures.csv (recorded training data)
└── models/              # MediaPipe .task files, auto-downloaded (git-ignored)
```

| File | Key contents | Responsibility |
|---|---|---|
| [`main.py`](main.py) | `main()` | Per tracking result: pose → current instrument → vibrato → draw → UI; handles clicks and keys |
| [`instruments.py`](instruments.py) | `Instrument`, `StrikeTracker`, `ZoneTracker`, `Circle`, `Rect`, three instruments + the AI-plays-all mode | Layout, hit/pluck logic and drawing for each instrument |
| [`stage.py`](stage.py) | `Scene`, `draw_buddy`, `two_bone`, `Stage` | Software 3D rendering and animation of the band |
| [`band.py`](band.py) | `Conductor`, `Agent`, `Drummer` … `Soloist`, `Band` | Shared state, per-agent decisions, 16th-note sequencer thread, sit-out logic |
| [`theory.py`](theory.py) | `detect_key`, `KeyTracker`, `chord_midis`, `snap_to_scale` | Key finding, I–V–vi–IV / i–VI–III–VII voicings, scales |
| [`sounds.py`](sounds.py) | `kick` … `lead`, `karplus_strong`, `SoundBank` | Procedural synthesis, cached and pre-rendered at startup |
| [`audio.py`](audio.py) | `Voice`, `Mixer`, `AudioEngine` | Up to 48 voices; sample-accurate delay; release groups; latency probe |
| [`ui.py`](ui.py) | `UI`, `play_top` | Instrument tabs, stage header, hint strip, help overlay, click hit-testing |
| [`tracking.py`](tracking.py) | `TrackingPipeline`, `OneEuro` | Threads; 640 px inference; stable hand IDs; dropout hold |
| [`gesture_model.py`](gesture_model.py) | `hand_features`, `GestureClassifier`, `GestureStabilizer` | Invariant features; NumPy forward pass; label stabilization |
| [`collect_gestures.py`](collect_gestures.py), [`train_gestures.py`](train_gestures.py) | — | Data collection and training/evaluation tools |
| [`gestures.py`](gestures.py), [`strings.py`](strings.py), [`pluck.py`](pluck.py) | `DrawGesture`, `StringManager`, `PluckDetector` | Guitar string mechanics |
| [`face_control.py`](face_control.py) | `MouthControl` | Face landmarks → vibrato 0..1 |
| [`benchmark.py`](benchmark.py) | `count_events` | Reproducible pluck-detection simulation |
| [`test_core.py`](test_core.py) | — | Unit and integration tests |

---

## Algorithms in detail

### Hand-tracking stabilization (`tracking.py`)
- **One-Euro filter** (Casiez et al., CHI 2012) on all landmarks: heavy smoothing when still, light when moving fast. Hands `mincutoff=2.0, beta=0.03`; face `1.5, 0.01`.
- **Stable hand IDs** by wrist-to-wrist distance (MediaPipe's left/right label can be unreliable), and a 4-frame **dropout hold**.
- **Inference at 640 px**; landmarks are normalized and scale back to the display frame.

### Strike, press and pluck detection
- **`StrikeTracker`** (drums): for each fingertip it takes the segment travelled since the previous frame and tests it against every pad (distance from the pad centre to the segment, with a 16 px margin). Entering — or flying right through — a pad is a hit if the motion is downward and ≥ 80 px/s, or sideways and ≥ 380 px/s; a downward velocity *onset* (≥ 420 px/s, rising edge) inside a pad is a hit too. 80 ms per-pad cooldown; strength from speed.
- **`ZoneTracker`** (piano): for each probe point (5 fingertips, plus the palm for drums) it tracks which zone it is in, with **hysteresis** (a margin to leave a zone) and **exclusive hit-testing** (piano black keys are tested first, so they win over the white key beneath). An *enter* counts as a press only if the probe's speed exceeds a threshold (30 px/s — a gentle press works) and the zone has cooled down; strength comes from speed. Piano also uses *exits* to release a note when you lift your finger, with a reference count so two fingers on one key hold it until both lift.
- **`PluckDetector`** (guitar): a pluck is a signed-distance **sign change** across the string line, with a 6 px dead-band, inside the string span ± 14 px — it catches slow touches and very fast swipes alike. Tuned with `benchmark.py`.

### Learned hand poses (`gesture_model.py`)
Landmarks 1–20 are expressed in a hand-centred frame (origin wrist, "up" = wrist → middle-finger base, unit = that distance), giving **translation, scale and in-plane-rotation invariance** by construction (unit-tested). Data is randomly mirrored, rotated ±12° and noised so one model serves both hands. A 40 → 64 → 32 → 5 MLP is trained with scikit-learn and exported as weights; inference is a NumPy forward pass (**0.02 ms per hand**), identical to scikit-learn (unit-tested). A stabilizer (EMA + 3-frame confirmation, min. confidence 0.55) prevents label flicker.

### Sound synthesis (`sounds.py`, `audio.py`)
- **Karplus–Strong** plucked strings (guitar), vectorized block-wise.
- **Drums:** kick = sine with a fast downward pitch sweep + click; snare = high-passed noise + two decaying tones; hi-hat / crash = differenced (high-passed) noise with different decays; ride = inharmonic partials + noise; toms = pitch-swept sines.
- **Piano / bass / lead:** additive synthesis with per-partial decay; piano adds string inharmonicity, a detuned second string and a hammer thump.
- **Mixer:** up to 48 voices, soft-clipped with `tanh`. Voices can have a **start delay** (sample-accurate strums and rolls), belong to a **release group** (piano key-up fades the note in ~50 ms), and be flagged **band** (exempt from palm-mute and vibrato, and quieter).
- **AI plays all (autopilot):** `Band.set_autopilot` fixes the key (`theory.AUTO_KEYS`, `K` cycles), drives the conductor's energy from a 16-bar arc (intro 0.15 → verse 0.45 → chorus 0.85 → verse 0.45) instead of measuring your playing, and makes the Soloist improvise scale motifs every two bars (silent during the intro).
- **Vibrato:** one shared 5.5 Hz LFO modulates the *playback speed* of the player's voices (±3 % ≈ ±50 cents) with linear interpolation.

### 3D stage rendering (`stage.py`)
`Scene` holds one figure's transform: a yaw (each robot turns toward the centre of the stage) and a camera pitch, then perspective-projects 3-D points (`k = D / (D − z)`). Primitives are queued with their depth and painted far-to-near: **boxes** cull back faces and Lambert-shade each visible face; **spheres** are shaded discs with an offset highlight; **capsules** (limbs, necks, stands) are layered thick lines with round caps; **drums and cymbals** are projected ellipses. Arms use analytic **two-bone IK** (law of cosines, elbow steered by a pole vector; unreachable targets are clamped). Per figure the animation inputs are `pulse` (1 → 0 after each note), left/right alternation, the note count and the beat phase. Cost: ~6 ms per frame for all five buddies.

### Pitch mapping (guitar, `strings.py`)
`t = ln(length / 70) / ln(0.6·frame_width / 70)`; note index `(1 − t)·(N − 1)` over three octaves of the active scale. A logarithmic mapping follows physics (frequency ∝ 1 / length).

### Key finding and harmony (`theory.py`)
A pitch-class histogram of your notes (12 s half-life) is correlated with the 24 Krumhansl–Kessler major/minor key profiles; a new key must beat the current one by 0.08 to take over. The agents voice chords from the key: bass in E2–D#3, guitar chords from E3, piano triads in C4–B4, lead in the octave above.

### The Soloist's call-and-response (`band.py`)
When you've been quiet for 1.5 s, energy is below 0.45 and a key is known, it takes the last four notes you played, keeps their **intervals** (the melodic shape), re-roots them on the key's tonic one or two octaves up and **snaps every note to the scale** — then waits two bars. If it has no material yet, it plays a motif from scale degrees 1-3-5-3.

### Face → sound (`face_control.py`)
`ratio = |lip_upper(13) − lip_lower(14)| / |forehead(10) − chin(152)|` → 0..1 between 0.025 and 0.10, smoothed.

### Latency probe (`audio.py`)
Each note carries the timestamp of the camera frame that triggered it; when the audio callback first renders it, latency = *callback time + PortAudio output delay − frame timestamp*. It covers tracking → sound, not the webcam's own capture delay.

---

## Measured results

### Pluck detection (simulated, reproducible: `python benchmark.py`)
A fingertip is simulated at 30 FPS with Gaussian landmark jitter, passed through the same One-Euro filter as the live tracker, then the real `PluckDetector` (300 trials per cell, 400 px string).

| jitter (px) | recall @150 px/s | @400 px/s | @1000 px/s | @2500 px/s | double-fire | false trig.: hover 6 px above | swipe past string end | approach and retreat |
|---|---|---|---|---|---|---|---|---|
| 0 | 100% | 100% | 100% | 100% | 0.0% | 0.0% | 0.0% | 0.0% |
| 1 | 100% | 100% | 100% | 100% | 0.0% | 0.0% | 0.0% | 0.0% |
| 2 | 100% | 100% | 100% | 100% | 0.0% | 0.0% | 0.0% | 0.0% |
| 4 | 100% | 100% | 100% | 100% | 0.0% | 0.0% | 0.0% | 0.7% |

The benchmark drove a design change: with the original 3 px dead-band, 4 px of jitter caused **8.7 %** false triggers on approach-and-retreat; sweeping it showed 6 px removes nearly all of them with no loss of recall. *Caveat:* a simulation of geometry and noise, not recorded human motion; a very light graze of a string may be missed.

### Speed and audio
- Tracking sustains **~29 FPS** on the development machine (macOS, CPU only), essentially the webcam's 30 FPS.
- Audio engine start-up (synthesizing 176 sounds, ~63 MB): ~1.2 s.
- Audio callback, **worst case** (48 voices + vibrato): median 0.47 ms, max 1.3 ms per 5.8 ms block.
- Pose classifier: 0.02 ms per hand. With the band running at 140 BPM and a piano player, the mixer peaked at 39 simultaneous voices without glitches.
- Tracking-to-sound latency is measured live in the side panel.

---

## Tuning constants

| Constant | File | Default | Effect |
|---|---|---|---|
| `StrikeTracker(enter_speed, fast_speed, down_speed, margin, cooldown)` | `instruments.py` | 80, 380, 420 px/s, 16 px, 0.08 s | Drum forgiveness vs. accidental hits |
| Piano `ZoneTracker(min_speed, margin)`, `N_WHITE`, `START_MIDI` | `instruments.py` | 30 px/s, 8 px, 15 keys, C4 | Key sensitivity and range |
| Drum `LAYOUT` | `instruments.py` | see file | Where the pads sit |
| `stage_height`, `STAGE_ORDER` | `ui.py`, `stage.py` | 20 % of height | Size and arrangement of the band |
| `PINCH_ON` / `PINCH_OFF` | `gestures.py` | 0.25 / 0.40 | Drawing sensitivity |
| `DEADBAND`, `END_MARGIN`, `COOLDOWN`, `STRONG_SPEED` | `pluck.py` | 6 px, 14 px, 0.08 s, 2200 px/s | Pluck sensitivity and volume curve |
| `INFER_W`, `FACE_EVERY`, `HOLD_FRAMES` | `tracking.py` | 640, 3, 4 | Speed / accuracy trade-off |
| `Conductor.energy` divisor, `level_of` thresholds | `band.py` | 16 onsets = full; 0.2 / 0.6 | How reactive the band is |
| `GROOVES`, `PATTERNS`, `STABS`, `PROGRESSIONS` | `band.py`, `theory.py` | see files | The band's musical vocabulary |
| `BAND_GAIN`, `KIND_GAIN` | `audio.py` | 0.55 | Band vs. player loudness, per-sound level |
| `VIB_RATE_HZ`, `VIB_MAX_DEPTH`, `MUTE_DECAY`, `RELEASE_DECAY` | `audio.py` | 5.5 Hz, 0.03, 0.7, 0.82 | Vibrato, palm-mute and key-release feel |
| `CLOSED`, `FULL` | `face_control.py` | 0.025, 0.10 | How wide the mouth must open |

---

## Testing

```bash
python test_core.py     # unit + integration tests, headless
python benchmark.py     # pluck-detection simulation
```

`test_core.py` needs no webcam or speakers. It covers: crossing geometry and plucks; pose features (rotation / scale / translation invariance, mirroring); NumPy classifier equals scikit-learn; stabilizer; key finding; the latency probe; palm-mute (and that it spares the band); **every synthesized sound is finite, in range and in tune**; mixer delay and release; `ZoneTracker` (fast strike hits, slow creep stays silent, re-hit after leaving); **drum strikes (normal hit, overshoot through the pad, creeping in, sideways drift vs. swipe, tap inside the pad, resting hand), piano (hold/release, black-over-white hit order, gentle presses) and guitar (power chord, fist = no pluck)** driven by simulated hands against a fake audio engine; **autopilot** (section/energy arc, fixed key, Soloist improvising with no player, nobody sits out, chord names); **band agents** (sit-out, mute, groove vs. energy, 4th-bar fill, Soloist answering in key and staying quiet when you play hard); the UI's click targets, the 3D stage (every mood renders, sitting-out robots look different) and the arm IK (bone lengths kept, unreachable targets clamped).

---

## Limitations and roadmap

**Known limitations**
- Tracking degrades with strong backlight or heavy motion blur; hit detection is 2-D (no fingertip depth), so a finger hovering in front of a pad still counts if it moves in fast.
- The band's agents are rule-based; the gesture model is only as good as the data you record; the mouth thresholds are not per-user calibrated.
- Latency read-out excludes the webcam's own capture delay.
- Sound quality is procedural — convincing, but not sampled instruments.
- The stage covers the top of the camera image, so it can overlap your head; the face mesh and your hands are drawn on top of it.

**Ideas for next steps**
- Tempo follow: estimate BPM from your onsets so the band locks to *you*.
- Replace an agent with a learned model (e.g. a small sequence model for the Soloist) behind the same `Agent` interface.
- Conducting: a raised hand controls band dynamics.
- Fretting with the second hand; selecting instruments by pointing/dwelling on tabs; more instruments (bass, vibraphone) as one class each.
- A browser version (MediaPipe web + Web Audio) as a GitHub Pages live demo; session recording; CI running `test_core.py`.

---

## Credits

- [MediaPipe](https://ai.google.dev/edge/mediapipe) (Google) — pre-trained hand and face landmark models.
- K. Karplus and A. Strong, *Digital Synthesis of Plucked-String and Drum Timbres*, Computer Music Journal, 1983.
- G. Casiez, N. Roussel, D. Vogel, *1€ Filter*, CHI 2012.
- C. Krumhansl and E. Kessler, *Tracing the Dynamic Changes in Perceived Tonal Organization…*, Psychological Review, 1982.
- Built with OpenCV, NumPy, scikit-learn and sounddevice.
