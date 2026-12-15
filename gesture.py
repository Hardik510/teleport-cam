"""Detects the "two fingers to the forehead" teleport gesture.

Uses Google's MediaPipe hand tracking (21 points per hand) and face detection.
The gesture counts when:
  * index and middle fingers are straight and held together,
  * ring and little fingers are curled,
  * the two fingertips sit on the forehead area of a detected face,
  * and this holds for a short moment (so a passing hand doesn't trigger it).
"""
import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_detection

WRIST, INDEX_MCP, INDEX_PIP, INDEX_TIP = 0, 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_PIP, RING_TIP, PINKY_PIP, PINKY_TIP = 14, 16, 18, 20


def _d(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


class GestureDetector:
    def __init__(self, hold_frames=6, window=9, cooldown=1.6):
        self.hands = mp_hands.Hands(
            static_image_mode=False, max_num_hands=2, model_complexity=0,
            min_detection_confidence=0.55, min_tracking_confidence=0.5)
        self.face = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.5)
        self.history = deque(maxlen=window)
        self.hold_frames = hold_frames
        self.cooldown = cooldown
        self.last_fire = 0.0
        self.last_face = None       # (box, time): face box in pixels
        self.armed = True           # must lower the hand before it can fire again
        self.clear_frames = 0
        self.debug = {}

    # ---- geometry helpers ----
    @staticmethod
    def _hand_pose_ok(p):
        """p: list of (x, y) in pixels for the 21 hand points."""
        w = p[WRIST]
        palm = _d(w, p[MIDDLE_MCP]) + 1e-6
        ext = lambda tip, pip: _d(w, p[tip]) > _d(w, p[pip]) * 1.12
        curled = lambda tip, pip: _d(w, p[tip]) < _d(w, p[pip]) * 1.08
        index_up = ext(INDEX_TIP, INDEX_PIP)
        middle_up = ext(MIDDLE_TIP, MIDDLE_PIP)
        together = _d(p[INDEX_TIP], p[MIDDLE_TIP]) < palm * 0.75
        others = curled(RING_TIP, RING_PIP) + curled(PINKY_TIP, PINKY_PIP)
        return index_up and middle_up and together and others >= 1

    def _forehead_zone(self, box):
        x, y, w, h = box
        # From slightly above the head down to just below the eyebrows.
        return (x - 0.10 * w, y - 0.35 * h, x + 1.10 * w, y + 0.42 * h)

    def process(self, frame_bgr):
        """Returns True once when the gesture is completed."""
        H, W = frame_bgr.shape[:2]
        small = cv2.resize(frame_bgr, (640, int(640 * H / W)))
        sh, sw = small.shape[:2]
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        now = time.time()

        face_res = self.face.process(rgb)
        box = None
        if face_res.detections:
            det = max(face_res.detections, key=lambda d: d.location_data.relative_bounding_box.width)
            rb = det.location_data.relative_bounding_box
            box = (rb.xmin * sw, rb.ymin * sh, rb.width * sw, rb.height * sh)
            self.last_face = (box, now)
        elif self.last_face and now - self.last_face[1] < 1.2:
            # A hand on the forehead can hide the face briefly; keep the last box.
            box = self.last_face[0]

        hit = False
        hand_res = self.hands.process(rgb)
        self.debug = {"face": box, "hands": [], "zone": None, "hit": False}
        if box is not None and hand_res.multi_hand_landmarks:
            zx0, zy0, zx1, zy1 = self._forehead_zone(box)
            self.debug["zone"] = (zx0, zy0, zx1, zy1)
            for lm in hand_res.multi_hand_landmarks:
                p = [(l.x * sw, l.y * sh) for l in lm.landmark]
                self.debug["hands"].append(p)
                if not self._hand_pose_ok(p):
                    continue
                tx = (p[INDEX_TIP][0] + p[MIDDLE_TIP][0]) / 2
                ty = (p[INDEX_TIP][1] + p[MIDDLE_TIP][1]) / 2
                if zx0 <= tx <= zx1 and zy0 <= ty <= zy1:
                    hit = True
        self.debug["hit"] = hit
        self.debug["scale"] = W / sw

        self.history.append(hit)
        self.clear_frames = 0 if hit else self.clear_frames + 1
        if not self.armed and self.clear_frames >= 8:
            self.armed = True
        if (self.armed and sum(self.history) >= self.hold_frames and now - self.last_fire > self.cooldown):
            self.last_fire = now
            self.armed = False
            self.history.clear()
            return True
        return False

    def close(self):
        self.hands.close()
        self.face.close()
