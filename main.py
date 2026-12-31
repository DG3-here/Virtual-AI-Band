"""AI Virtual Orchestra: play virtual instruments with your hands, shape the sound with your face,
and jam with a band of five AI agents that listen to you.

    python main.py
"""
import time

import cv2

import render
from audio import AudioEngine
from band import Band
from face_control import MouthControl
from gesture_model import GestureClassifier, GestureStabilizer
from instruments import ORDER, Ctx
from tracking import TrackingPipeline
from ui import UI, play_top

WINDOW = "AI Virtual Orchestra"


def main():
    pipe = TrackingPipeline()
    audio = AudioEngine()
    band = Band(audio)
    ctx = Ctx(audio, band, pipe.width, pipe.height, top=play_top(pipe.height))
    instruments = {cls.name: cls(ctx) for cls in ORDER}
    names = list(instruments)
    current = names[0]
    band.set_user_instrument(current)
    ui = UI(pipe.width, pipe.height, instruments, band)

    clf = GestureClassifier.load()
    stab = GestureStabilizer(clf) if clf else None
    ctx.gate_on = bool(clf and "pinch" in clf.classes)
    if clf:
        print(f"Gesture model loaded: {clf.classes} (held-out accuracy {clf.meta.get('cv_accuracy', float('nan')):.0%})")
    else:
        print("No gesture model yet - run collect_gestures.py then train_gestures.py to enable pose control.")

    mouth, vibrato_on, show_face = MouthControl(), True, True
    clicks = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks.append((x, y))

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)

    def select(name):
        nonlocal current
        if name != current:
            instruments[current].on_exit()
            current = name
            band.set_user_instrument(current)
            instruments[current].on_enter()

    def handle_clicks():                                      # mouse: tabs, band button, agent cards
        while clicks:
            act = ui.hit(*clicks.pop(0))
            if act and act[0] == "instrument": select(act[1])
            elif act and act[0] == "band": band.toggle()
            elif act and act[0] == "agent":
                for a in band.agents:
                    if a.name == act[1]: a.muted = not a.muted

    last_id, fps, last_t = 0, 0.0, time.perf_counter()
    while True:
        res = pipe.latest(last_id)
        handle_clicks()                                       # every loop, not only on new camera frames
        if res is None:
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            time.sleep(0.001)
            continue
        last_id, now = res.id, res.t
        frame, hands = res.frame.copy(), res.hands
        inst = instruments[current]

        handle_clicks()

        poses = stab.update(hands) if stab else {}
        audio.set_muted(inst.fist_mutes and any(label == "fist" for label, _ in poses.values()))  # fist = palm mute
        inst.update(hands, poses, now, res.t)

        vibrato = mouth.update(res.face)
        audio.set_vibrato(vibrato if vibrato_on else 0.0)

        ui.draw_stage(frame)                                 # the band performs above you...
        if res.face is not None and show_face:
            render.draw_face(frame, res.face)
        inst.draw(frame, now)
        for pts in hands.values():
            render.draw_hand(frame, pts)
        render.draw_pose_labels(frame, hands, poses)

        fps = 0.9 * fps + 0.1 / max(now - last_t, 1e-6)
        last_t = now
        lat = audio.latency_stats()
        ui.draw_overlay(frame, {
            "current": current, "fps": fps, "hint": inst.hint, "vibrato": vibrato if vibrato_on else None,
            "latency": f"{lat[0]:.0f} ms (p95 {lat[1]:.0f})" if lat else None,
            "gesture_text": ("poses: fist=mute peace=chord point=octave" if clf else "poses: no model yet")
                            if current == "guitar" else None,
        })
        cv2.imshow(WINDOW, frame)

        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"): break
        elif ord("1") <= k < ord("1") + len(names): select(names[k - ord("1")])
        elif k == 9: select(names[(names.index(current) + 1) % len(names)])
        elif k == ord("b"): band.toggle()
        elif k == ord("c"): inst.clear()
        elif k == ord("u"): inst.undo()
        elif k in (ord("s"), ord("k")): inst.cycle()
        elif k == ord("f"): show_face = not show_face
        elif k == ord("v"): vibrato_on = not vibrato_on
        elif k == ord("h"): ui.toggle_help()
        elif k == ord("g") and clf and "pinch" in clf.classes: ctx.gate_on = not ctx.gate_on
        elif k == ord("="): band.change_tempo(+5)
        elif k == ord("-"): band.change_tempo(-5)

    cv2.destroyAllWindows()
    instruments[current].on_exit()
    band.close()
    pipe.close()
    audio.close()


if __name__ == "__main__":
    main()
