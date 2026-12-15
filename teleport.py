"""Teleport Cam: vanish from video calls with a two-finger salute.

Reads your webcam, and sends a "virtual camera" picture that Google Meet (or Zoom,
Teams...) can use. Put two fingers on your forehead and hold for a moment: you
teleport out and the call sees the empty room. Do it again to come back.

Keys in the preview window:
  T      teleport out / back manually
  SPACE  re-capture the empty room (step out of frame first)
  C      switch to the next webcam
  Q/Esc  quit

Speed: the webcam is read on its own thread (always the newest frame, no
backlog), gestures are checked on another thread, and the body mask is only
computed when it is needed.
"""
import json
import os
import sys
import threading
import time

import cv2
import numpy as np

from gesture import GestureDetector
from effects import Segmenter, Background, teleport_frame

APP = "Teleport Cam"
W, H, FPS = 1280, 720, 30
EFFECT_SECONDS = 0.75
LEARN_EVERY = 6          # learn the empty room every N frames while visible
PREVIEW_SIZE = (960, 540)
if sys.platform == "win32":
    _DATA = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "TeleportCam")
elif sys.platform == "darwin":
    _DATA = os.path.expanduser("~/Library/Application Support/TeleportCam")
else:
    _DATA = os.path.expanduser("~/.teleportcam")
CONFIG = os.path.join(_DATA, "config.json")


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
    backend = {"win32": cv2.CAP_DSHOW, "darwin": cv2.CAP_AVFOUNDATION}.get(sys.platform, cv2.CAP_ANY)
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        return None
    # Many webcams only reach 30 fps at 720p in MJPG format on Windows.
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    cap.set(cv2.CAP_PROP_FPS, FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        return None
    return cap


class CameraThread:
    """Reads the webcam continuously and keeps only the newest frame."""

    def __init__(self, cap):
        self.cap = cap
        self.frame = None
        self.seq = 0
        self.cond = threading.Condition()
        self.running = True
        self.fps = 0.0
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        last = time.time()
        while self.running:
            ok, f = self.cap.read()
            if not ok or f is None:
                time.sleep(0.01)
                continue
            now = time.time()
            self.fps = 0.9 * self.fps + 0.1 * (1.0 / max(1e-3, now - last))
            last = now
            with self.cond:
                self.frame = f
                self.seq += 1
                self.cond.notify_all()

    def read(self, last_seq):
        """Wait for a frame newer than last_seq; returns (frame, seq)."""
        with self.cond:
            self.cond.wait_for(lambda: self.seq != last_seq or not self.running, timeout=1.0)
            return self.frame, self.seq

    def stop(self):
        self.running = False
        self.t.join(timeout=2)
        self.cap.release()


class GestureThread:
    """Runs hand/face tracking on the newest frame without slowing the video."""

    def __init__(self):
        self.detector = GestureDetector()
        self.frame = None
        self.fired = False
        self.hit = False
        self.enabled = True
        self.lock = threading.Lock()
        self.new = threading.Event()
        self.running = True
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def submit(self, frame):
        with self.lock:
            self.frame = frame
        self.new.set()

    def take_fired(self):
        with self.lock:
            f, self.fired = self.fired, False
        return f

    def _run(self):
        while self.running:
            if not self.new.wait(timeout=0.5):
                continue
            self.new.clear()
            with self.lock:
                frame = self.frame
            if frame is None or not self.enabled:
                continue
            fired = self.detector.process(frame)
            self.hit = bool(self.detector.debug.get("hit"))
            if fired:
                with self.lock:
                    self.fired = True

    def stop(self):
        self.running = False
        self.new.set()
        self.t.join(timeout=2)
        self.detector.close()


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
    """Status bar on the (smaller) preview only, never sent to the meeting."""
    out = cv2.resize(img, PREVIEW_SIZE, interpolation=cv2.INTER_AREA)
    pw = PREVIEW_SIZE[0]
    cv2.rectangle(out, (0, 0), (pw, 56 if sub else 38), (0, 0, 0), -1)
    cv2.putText(out, text, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
    if sub:
        cv2.putText(out, sub, (12, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    return out


def main():
    cfg = load_config()
    cv2.namedWindow(APP, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(APP, *PREVIEW_SIZE)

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

    camera = CameraThread(cap)
    gestures = GestureThread()
    vcam, vcam_err = open_virtual_camera()
    segmenter = Segmenter()
    bg = Background()
    rng = np.random.default_rng()

    # States: capture -> visible <-> out/gone/in
    state = "capture"
    capture_start = time.time()
    bg.begin_capture()
    effect_start = 0.0
    seq = 0
    n = 0
    out_fps, last_t = 0.0, time.time()
    full_mask = small_mask = None

    while True:
        frame, seq = camera.read(seq)
        if frame is None:
            continue
        if frame.shape[1] != W or frame.shape[0] != H:
            frame = cv2.resize(frame, (W, H))
        n += 1
        now = time.time()

        gestures.enabled = state in ("visible", "gone")
        gestures.submit(frame)
        fired = gestures.take_fired() if gestures.enabled else False

        # The body mask is only needed while vanishing/vanished, or now and then to learn the room.
        need_mask = state in ("capture", "out", "gone", "in") or (state == "visible" and n % LEARN_EVERY == 0)
        if need_mask:
            full_mask, small_mask = segmenter.mask(frame)

        if state == "capture":
            t = now - capture_start
            out = frame
            if t < 3:
                preview = draw_status(frame, f"Step out of the picture: capturing the empty room in {3 - int(t)}...",
                                      "Press S to skip (not recommended)", (0, 200, 255))
            else:
                # Only the parts of the picture where you are NOT visible are used.
                bg.add_capture_frame(frame, small_mask)
                cov = bg.capture_coverage()
                visible = float(small_mask.mean()) > 0.01
                if visible:
                    msg = f"I can still see you: step fully out of the picture   (room captured {cov * 100:.0f}%)"
                else:
                    msg = f"Capturing the empty room... {cov * 100:.0f}%"
                preview = draw_status(frame, msg, "Press S to finish now", (0, 200, 255))
                if (cov >= 0.995 and t > 4.5) or t > 15:
                    bg.finish_capture()
                    state = "visible"
                    continue
        else:
            if state == "visible":
                if need_mask:
                    bg.update(frame, small_mask)
                out = frame
                if fired:
                    state, effect_start = "out", now
            elif state == "out":
                p = min(1.0, (now - effect_start) / EFFECT_SECONDS)
                out = teleport_frame(frame, full_mask, bg.fill(frame, small_mask), p, rng)
                if p >= 1.0:
                    state = "gone"
            elif state == "gone":
                out = bg.fill(frame, small_mask)
                if fired:
                    state, effect_start = "in", now
            elif state == "in":
                p = 1.0 - min(1.0, (now - effect_start) / EFFECT_SECONDS)
                out = teleport_frame(frame, full_mask, bg.fill(frame, small_mask), p, rng)
                if p <= 0.0:
                    state = "visible"

            labels = {
                "visible": ("VISIBLE: two fingers on your forehead to teleport out", (80, 220, 120)),
                "out": ("Teleporting...", (255, 220, 120)),
                "gone": ("GONE: the call sees an empty room. Same gesture to come back", (90, 160, 255)),
                "in": ("Coming back...", (255, 220, 120)),
            }
            text, col = labels[state]
            room = "room: captured" if bg.captured else f"room: {bg.coverage() * 100:.0f}% known (press SPACE + step out for a clean room)"
            hint = f"T: teleport  SPACE: re-capture  C: webcam  Q: quit  |  {room}  |  cam {camera.fps:.0f} / out {out_fps:.0f} fps"
            if vcam is None:
                text, col = ("Virtual camera not available: install OBS Studio, start its Virtual Camera once, then restart"
                             if sys.platform == "darwin" else
                             "Virtual camera not available: install OBS Studio (free), then restart"), (90, 90, 255)
                hint = f"Details: {vcam_err[:90]}" if vcam_err else hint
            preview = draw_status(out, text, hint, col)
            if gestures.hit:
                cv2.circle(preview, (PREVIEW_SIZE[0] - 24, 19), 9, (80, 220, 255), -1, cv2.LINE_AA)

        if vcam is not None:
            try:
                vcam.send(out)
            except Exception:
                pass

        t = time.time()
        out_fps = 0.9 * out_fps + 0.1 * (1.0 / max(1e-3, t - last_t))
        last_t = t

        cv2.imshow(APP, preview)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if cv2.getWindowProperty(APP, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key in (ord("s"), ord("S")) and state == "capture":
            bg.finish_capture()
            state = "visible"
        elif key == ord(" "):
            state, capture_start = "capture", time.time()
            bg.begin_capture()
        elif key in (ord("t"), ord("T")):
            if state == "visible":
                full_mask, small_mask = segmenter.mask(frame)
                state, effect_start = "out", now
            elif state == "gone":
                state, effect_start = "in", now
        elif key in (ord("c"), ord("C")):
            for step in range(1, 6):
                nxt = (cam_index + step) % 6
                new = open_camera(nxt)
                if new is not None:
                    camera.stop()
                    camera, cam_index, seq = CameraThread(new), nxt, 0
                    cfg["camera"] = cam_index
                    save_config(cfg)
                    bg = Background()
                    state = "visible"
                    break

    camera.stop()
    gestures.stop()
    if vcam is not None:
        vcam.close()
    segmenter.close()
    cv2.destroyAllWindows()


def selftest():
    """Used by the automated build to check the packaged app really works."""
    frame = np.full((H, W, 3), 120, np.uint8)
    cv2.circle(frame, (640, 300), 120, (60, 80, 160), -1)
    det, seg, bg = GestureDetector(), Segmenter(), Background()
    full, small = seg.mask(frame)
    det.process(frame)
    bg.update(frame, small)
    out = teleport_frame(frame, full, bg.fill(frame, small), 0.5, np.random.default_rng(0))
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
    elif sys.platform == "darwin":
        import subprocess
        msg = f"Teleport Cam stopped: {exc}. Details saved in {log_dir}/error.log".replace('"', "'")
        subprocess.run(["osascript", "-e", f'display alert "Teleport Cam" message "{msg}" as critical'], check=False)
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
