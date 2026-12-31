<div align="center">

<img src="docs/banner.svg" alt="AI Virtual Orchestra" width="100%">

<br>

[![Live site](https://img.shields.io/badge/live%20site-ai--virtual--orchestra.vercel.app-5be37d?style=for-the-badge&labelColor=0b0d14)](https://ai-virtual-orchestra.vercel.app)
![Python](https://img.shields.io/badge/python-3.12-4aa8ff?style=for-the-badge&labelColor=0b0d14)
![MediaPipe](https://img.shields.io/badge/MediaPipe-hands%20%2B%20face-ff7ad9?style=for-the-badge&labelColor=0b0d14)
![NumPy](https://img.shields.io/badge/audio%20%26%203D-pure%20NumPy-ffc24a?style=for-the-badge&labelColor=0b0d14)

**A real-time computer vision instrument.** Your webcam tracks every finger of both hands and your face.<br>
Play guitar, drums and piano in mid-air, or let a band of five AI buddies play for you.

</div>

<br>

<div align="center">
<img src="site/img/piano.jpg" alt="The interface: instrument tabs, the band stage and a piano keyboard" width="92%">
<br><sub>The interface, rendered without a camera feed. In the app this is drawn over your live webcam image.</sub>
</div>

<br>

## <img src="docs/icons/bolt.svg" width="28" align="top"> Highlights

<table>
<tr>
<td width="33%" valign="top"><img src="docs/icons/hand.svg" width="34"><br><b>Two-hand tracking</b><br><sub>21 landmarks per hand, smoothed with a One Euro filter, so notes are not missed and not doubled.</sub></td>
<td width="33%" valign="top"><img src="docs/icons/drum.svg" width="34"><br><b>Overshoot-proof drums</b><br><sub>The whole fingertip path is swept against each pad, so a fast strike that flies past still lands.</sub></td>
<td width="33%" valign="top"><img src="docs/icons/piano.svg" width="34"><br><b>A real piano</b><br><sub>25 keys across the screen. Hold to sustain, lift to release, play chords with several fingers.</sub></td>
</tr>
<tr>
<td valign="top"><img src="docs/icons/face.svg" width="34"><br><b>Face-controlled vibrato</b><br><sub>Open your mouth wider for deeper vibrato, measured from face landmarks.</sub></td>
<td valign="top"><img src="docs/icons/brain.svg" width="34"><br><b>Your own gesture model</b><br><sub>Train a small neural net on your hand poses. Inference runs in pure NumPy in 0.02 ms.</sub></td>
<td valign="top"><img src="docs/icons/band.svg" width="34"><br><b>A band that listens</b><br><sub>Five buddies detect your key and energy and play along. Or hand them the whole song.</sub></td>
</tr>
</table>

<br>

## <img src="docs/icons/wave.svg" width="28" align="top"> How it works

<div align="center">
<img src="docs/workflow.svg" alt="Workflow: webcam to MediaPipe to smoothing to play logic to audio engine to speakers, with the band feeding the audio engine" width="100%">
</div>

<br>

## <img src="docs/icons/music.svg" width="28" align="top"> Instruments

<table>
<tr>
<td width="50%" valign="top">
<img src="site/img/drums.jpg" width="100%"><br>
<img src="docs/icons/drum.svg" width="22" align="top"> <b>Drums</b><br>
<sub>Eight pads. Strike with any fingertip or fist. Faster strike, louder hit.</sub>
</td>
<td width="50%" valign="top">
<img src="site/img/auto.jpg" width="100%"><br>
<img src="docs/icons/play.svg" width="22" align="top"> <b>AI plays all</b><br>
<sub>Hands off. The band builds intro, verse, chorus and verse on its own. Press <kbd>K</kbd> to change key.</sub>
</td>
</tr>
</table>

| | Instrument | How you play it |
|---|---|---|
| <img src="docs/icons/guitar.svg" width="26"> | **Guitar** | Pinch thumb and index, drag and release to draw a string. Swipe a fingertip across it. Longer string, lower note. |
| <img src="docs/icons/drum.svg" width="26"> | **Drums** | Eight pads: kick, snare, hi-hat, three toms, crash and ride. |
| <img src="docs/icons/piano.svg" width="26"> | **Piano** | Full keyboard, C4 to C6. Held keys sustain, lifted keys release. |
| <img src="docs/icons/band.svg" width="26"> | **AI plays all** | You watch. Five buddies perform a full arrangement. |

<br>

## <img src="docs/icons/band.svg" width="28" align="top"> Meet the band

<div align="center">
<img src="site/img/band.png" alt="Five cute 3D band buddies on a stage" width="100%">
</div>

Five buddies drawn by a small **software 3D engine** written for this project (NumPy and OpenCV, no 3D library): Guitarist, Keys, Drummer, Bassist and Soloist. They bounce to the beat, nod on every note and sing along. Pick an instrument and the buddy who covers it sits out. Click any buddy to mute it.

> They are rule-based musicians that share a conductor (key, tempo, energy). They are not neural networks or LLMs, and the project does not claim otherwise.

<br>

## <img src="docs/icons/cam.svg" width="28" align="top"> Quick start

```bash
git clone https://github.com/DG3-here/ai-virtual-orchestra.git
cd ai-virtual-orchestra
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python main.py
```

Needs a webcam and speakers. The hand and face models download on first run.

| Key | Action | Key | Action |
|---|---|---|---|
| <kbd>1</kbd> to <kbd>4</kbd> | Choose instrument | <kbd>B</kbd> | Band on or off |
| <kbd>K</kbd> | Change key (AI plays all) | <kbd>=</kbd> <kbd>-</kbd> | Tempo |
| <kbd>V</kbd> | Vibrato on or off | <kbd>H</kbd> | Help |
| <kbd>Q</kbd> | Quit | | |

<br>

## <img src="docs/icons/check.svg" width="28" align="top"> Measured results

<div align="center">

| Pluck recall | False triggers | Gesture inference | 3D band render |
|:---:|:---:|:---:|:---:|
| **100%** | **under 1%** | **0.02 ms** | **about 6 ms** |
| simulated strums | at 4 px jitter | per hand, NumPy | per frame |

</div>

Numbers come from `benchmark.py` (a simulation) and timing scripts in this repo. Live feel depends on your camera and speakers.

<br>

## <img src="docs/icons/cube.svg" width="28" align="top"> Built with

`Python 3.12` · `MediaPipe Tasks` · `OpenCV` · `NumPy` · `sounddevice` · `scikit-learn` (training only) · Karplus-Strong synthesis · Krumhansl-Schmuckler key finding · two-bone inverse kinematics

<br>

<div align="center"><sub>Made with computer vision and a lot of tiny sine waves.</sub></div>
