"""Teleport Cam: vanish from video calls with a two-finger salute.

Reads your webcam, and sends a "virtual camera" picture that Google Meet (or Zoom,
Teams...) can use. Put two fingers on your forehead and hold for a moment: you
teleport out and the call sees the empty room. Do it again to come back.

Keys in the preview window:
  T      teleport out / back manually
  SPACE  re-capture the empty room (step out of frame first)
  C      switch to the next webcam
  Q/Esc  quit
"""
import json
import os
import sys
import time

import cv2
import numpy as np

from gesture import GestureDetector
from effects import Segmenter, Background, teleport_frame

APP = "Teleport Cam"
W, H, FPS = 1280, 720, 30
EFFECT_SECONDS = 0.75
CONFIG = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "TeleportCam", "config.json")


def load_config():
    try:
        with open(CONFIG) as f:
            return json.load(f)
    except Exception:
        return {"camera": 0}


def save_config(cfg):
    try:
        os.makedirs(os.path.dirname(CONFIG), exist_ok=True)
        with open(CONFIG, "w") as f:
            json.dump(cfg, f)
    except Exception:
        pass


def open_camera(index):
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    cap.set(cv2.CAP_PROP_FPS, FPS)
    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        return None
    return cap


def open_virtual_camera():
    try:
        import pyvirtualcam
        cam = pyvirtualcam.Camera(width=W, height=H, fps=FPS, fmt=pyvirtualcam.PixelFormat.BGR)
        return cam, None
    except Exception as e:
        return None, str(e)


def message_screen(lines, color=(255, 255, 255)):
    img = np.full((H, W, 3), 18, np.uint8)
    y = H // 2 - 30 * len(lines) // 2
    for i, line in enumerate(lines):
        scale = 1.0 if i == 0 else 0.7
        thick = 2 if i == 0 else 1
        (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        cv2.putText(img, line, ((W - tw) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
        y += int(th * 2.2)
    return img


def draw_status(img, text, sub=None, color=(80, 220, 120)):
    """Status bar on the preview only (never sent to the meeting)."""
    out = img.copy()
    cv2.rectangle(out, (0, 0), (W, 64 if sub else 44), (0, 0, 0), -1)
    cv2.putText(out, text, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    if sub:
        cv2.putText(out, sub, (16, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
    return out


def main():
    cfg = load_config()
    cv2.namedWindow(APP, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(APP, 960, 540)

    cam_index = int(cfg.get("camera", 0))
    cap = open_camera(cam_index)
    if cap is None:
        for i in range(0, 5):
            cap = open_camera(i)
            if cap:
                cam_index = i
                break
    if cap is None:
        cv2.imshow(APP, message_screen(["No webcam found", "Plug in a webcam and start Teleport Cam again.", "Press any key to close."], (90, 90, 255)))
        cv2.waitKey(0)
        return

    vcam, vcam_err = open_virtual_camera()

    detector = GestureDetector()
    segmenter = Segmenter()
    bg = Background()
    rng = np.random.default_rng()

    # States: capture -> visible <-> out/gone/in
    state = "capture"
    capture_start = time.time()
    capture_frames = []
    effect_start = 0.0

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            time.sleep(0.05)
            continue
        if frame.shape[1] != W or frame.shape[0] != H:
            frame = cv2.resize(frame, (W, H))

        now = time.time()
        mask = segmenter.mask(frame)
        fired = detector.process(frame) if state in ("visible", "gone") else False

        if state == "capture":
            t = now - capture_start
            left = 5 - t
            if left > 3:
                out = frame
                preview = draw_status(frame, f"Step out of the picture: capturing the empty room in {int(left - 2)}...",
                                      "Press S to skip (it will learn the room as you move)", (0, 200, 255))
            elif left > 0:
                capture_frames.append(frame.copy())
                out = frame
                preview = draw_status(frame, "Capturing the empty room... stay out of the picture", None, (0, 200, 255))
            else:
                if capture_frames:
                    bg.capture(capture_frames[-40:])
                capture_frames = []
                state = "visible"
                continue
        else:
            if state == "visible":
                bg.update(frame, mask)
                out = frame
                if fired:
                    state, effect_start = "out", now
            elif state == "out":
                p = min(1.0, (now - effect_start) / EFFECT_SECONDS)
                out = teleport_frame(frame, mask, bg.fill(frame, mask), p, rng)
                if p >= 1.0:
                    state = "gone"
            elif state == "gone":
                out = bg.fill(frame, mask)
                if fired:
                    state, effect_start = "in", now
            elif state == "in":
                p = 1.0 - min(1.0, (now - effect_start) / EFFECT_SECONDS)
                out = teleport_frame(frame, mask, bg.fill(frame, mask), p, rng)
                if p <= 0.0:
                    state = "visible"

            labels = {
                "visible": ("VISIBLE: two fingers on your forehead to teleport out", (80, 220, 120)),
                "out": ("Teleporting...", (255, 220, 120)),
                "gone": ("GONE: the call sees an empty room. Same gesture to come back", (90, 160, 255)),
                "in": ("Coming back...", (255, 220, 120)),
            }
            text, col = labels[state]
            hint = "T: teleport   SPACE: re-capture room   C: next webcam   Q: quit"
            if vcam is None:
                text, col = "Virtual camera not available: install OBS Studio (free), then restart", (90, 90, 255)
                hint = f"Details: {vcam_err[:90]}" if vcam_err else hint
            elif not bg.has_full_room() and state == "visible":
                hint = "Tip: press SPACE and step out for 3 s for a perfect empty room. " + "T/C/Q keys"
            preview = draw_status(out, text, hint, col)
            if detector.debug.get("hit"):
                cv2.circle(preview, (W - 30, 22), 10, (80, 220, 255), -1, cv2.LINE_AA)

        if vcam is not None:
            try:
                vcam.send(out)
            except Exception:
                pass

        cv2.imshow(APP, preview)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if cv2.getWindowProperty(APP, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key in (ord("s"), ord("S")) and state == "capture":
            capture_frames = []
            state = "visible"
        elif key == ord(" "):
            state, capture_start, capture_frames = "capture", time.time(), []
        elif key in (ord("t"), ord("T")):
            if state == "visible":
                state, effect_start = "out", now
            elif state == "gone":
                state, effect_start = "in", now
        elif key in (ord("c"), ord("C")):
            for step in range(1, 6):
                nxt = (cam_index + step) % 6
                new = open_camera(nxt)
                if new is not None:
                    cap.release()
                    cap, cam_index = new, nxt
                    cfg["camera"] = cam_index
                    save_config(cfg)
                    bg = Background()
                    state = "visible"
                    break


    cap.release()
    if vcam is not None:
        vcam.close()
    detector.close()
    segmenter.close()
    cv2.destroyAllWindows()


def selftest():
    """Used by the automated build to check the packaged app really works."""
    frame = np.full((H, W, 3), 120, np.uint8)
    cv2.circle(frame, (640, 300), 120, (60, 80, 160), -1)
    det, seg, bg = GestureDetector(), Segmenter(), Background()
    m = seg.mask(frame)
    det.process(frame)
    bg.update(frame, m)
    out = teleport_frame(frame, m, bg.fill(frame, m), 0.5, np.random.default_rng(0))
    assert out.shape == frame.shape
    det.close(); seg.close()
    print("SELFTEST OK")


def report_crash(exc):
    import traceback
    log_dir = os.path.dirname(CONFIG)
    try:
        os.makedirs(log_dir, exist_ok=True)
        with open(os.path.join(log_dir, "error.log"), "w") as f:
            traceback.print_exc(file=f)
    except Exception:
        pass
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.user32.MessageBoxW(0, f"Teleport Cam stopped:\n{exc}\n\nDetails saved in {log_dir}\\error.log", APP, 0x10)
    else:
        raise exc


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
        sys.exit(0)
    try:
        main()
    except Exception as e:
        report_crash(e)
