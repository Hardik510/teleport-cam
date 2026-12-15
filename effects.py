"""Person segmentation, empty-room background and the teleport effect."""
import cv2
import mediapipe as mp
import numpy as np


class Segmenter:
    """Soft person mask (0..1 float32) using MediaPipe Selfie Segmentation."""

    def __init__(self):
        self.seg = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)
        self.prev = None

    def mask(self, frame_bgr):
        H, W = frame_bgr.shape[:2]
        small = cv2.resize(frame_bgr, (640, int(640 * H / W)))
        res = self.seg.process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        m = res.segmentation_mask
        if m is None:
            m = np.zeros(small.shape[:2], np.float32)
        m = cv2.resize(m.astype(np.float32), (W, H))
        # Smooth over time to avoid flicker at the edges.
        self.prev = m if self.prev is None or self.prev.shape != m.shape else 0.55 * m + 0.45 * self.prev
        return self.prev

    def close(self):
        self.seg.close()


class Background:
    """Keeps an image of the empty room.

    * Captured at start-up while you step out of frame (best).
    * Then refreshed slowly wherever you are *not* standing, so lighting changes
      during the call are picked up.
    * Spots never seen without you are filled in by inpainting.
    """

    def __init__(self):
        self.plate = None       # float32 BGR
        self.known = None       # float32 0..1: how sure we are about each pixel
        self._filled = None
        self._age = 0

    def capture(self, frames):
        stack = np.stack([f.astype(np.float32) for f in frames])
        self.plate = np.median(stack, axis=0)
        self.known = np.ones(self.plate.shape[:2], np.float32)
        self._filled = None

    def update(self, frame, person_mask, rate=0.04):
        f = frame.astype(np.float32)
        free = (1.0 - cv2.dilate(person_mask, np.ones((35, 35), np.uint8))).clip(0, 1)
        if self.plate is None or self.plate.shape != f.shape:
            self.plate = f.copy()
            self.known = (free > 0.9).astype(np.float32)
            self._filled = None
            return
        a = (free * rate)[..., None]
        self.plate = self.plate * (1 - a) + f * a
        self.known = np.maximum(self.known, (free > 0.9).astype(np.float32))

    def _plate_filled(self):
        self._age += 1
        if self._filled is None or self._age > 45:
            self._age = 0
            plate = np.clip(self.plate, 0, 255).astype(np.uint8)
            holes = ((self.known < 0.5) * 255).astype(np.uint8)
            if holes.any():
                # Inpaint at half size for speed, then use only inside the holes.
                small = cv2.resize(plate, None, fx=0.5, fy=0.5)
                hs = cv2.resize(holes, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
                filled = cv2.resize(cv2.inpaint(small, hs, 7, cv2.INPAINT_TELEA), (plate.shape[1], plate.shape[0]))
                hm = cv2.GaussianBlur(holes, (21, 21), 0).astype(np.float32)[..., None] / 255
                plate = (plate * (1 - hm) + filled * hm).astype(np.uint8)
            self._filled = plate.astype(np.float32)
        return self._filled

    def has_full_room(self):
        return self.known is not None and float(self.known.mean()) > 0.995

    def fill(self, frame, person_mask):
        """Live frame with the person replaced by the empty room."""
        if self.plate is None:
            return frame.copy()
        m = cv2.GaussianBlur(cv2.dilate(person_mask, np.ones((31, 31), np.uint8)), (31, 31), 0)[..., None]
        plate = self._plate_filled() * self._gain(frame, person_mask)
        out = frame.astype(np.float32) * (1 - m) + plate * m
        return np.clip(out, 0, 255).astype(np.uint8)

    def _gain(self, frame, person_mask):
        """Webcams change brightness and colour on their own. Match the saved room
        to the live picture using the areas where you are not standing."""
        small_f = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
        small_p = cv2.resize(self._filled, (160, 90), interpolation=cv2.INTER_AREA)
        free = cv2.resize(person_mask, (160, 90)) < 0.2
        if free.sum() < 500:
            return np.ones(3, np.float32)
        g = (small_f[free].mean(axis=0) + 1) / (small_p[free].mean(axis=0) + 1)
        g = np.clip(g, 0.6, 1.6).astype(np.float32)
        self._g = g if getattr(self, "_g", None) is None else 0.8 * self._g + 0.2 * g
        return self._g


def teleport_frame(frame, person_mask, empty, p, rng):
    """Blend between you (p=0) and the empty room (p=1) with a teleport effect.

    The body squeezes into a bright vertical line, with flickering streaks and an
    outline glow, then vanishes. Played backwards it brings you back.
    """
    H, W = frame.shape[:2]
    if p <= 0:
        return frame
    if p >= 1:
        return empty

    m = person_mask
    ys, xs = np.where(m > 0.5)
    if len(xs) < 50:
        a = p
        return cv2.addWeighted(frame, 1 - a, empty, a, 0)
    cx = float(np.median(xs))
    y0, y1 = int(ys.min()), int(ys.max())

    # 1) Squeeze the person horizontally towards their centre line.
    squeeze = max(0.04, 1.0 - 0.96 * (p ** 1.6))
    M = np.float32([[squeeze, 0, cx * (1 - squeeze)], [0, 1, 0]])
    person = cv2.warpAffine(frame, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    pm = cv2.warpAffine(m, M, (W, H), flags=cv2.INTER_LINEAR)

    # 2) Vertical smear, growing as the effect progresses.
    k = 1 + int(60 * p)
    if k > 1:
        person = cv2.blur(person, (1, k))
        pm = cv2.blur(pm, (1, k))

    # 3) Brighten (energy) and fade out.
    glow = 1.0 + 0.55 * np.sin(np.pi * min(1.0, p * 1.15))
    person = np.clip(person.astype(np.float32) * glow + 18 * p, 0, 255)
    alpha = (pm * (1.0 - p ** 2.2))[..., None]
    out = empty.astype(np.float32) * (1 - alpha) + person * alpha

    # 4) Thin flickering vertical streaks over the body area.
    streaks = np.zeros((H, W), np.float32)
    half = max(6, int((xs.max() - xs.min()) * 0.55 * squeeze))
    n = int(14 * (1 - abs(0.5 - p) * 1.2)) + 3
    for _ in range(n):
        x = int(cx + rng.normal(0, half * 0.6))
        if 0 <= x < W:
            top = max(0, y0 - int(rng.uniform(0, 80)))
            bot = min(H - 1, y1 + int(rng.uniform(0, 40)))
            cv2.line(streaks, (x, top), (x, bot), float(rng.uniform(0.35, 1.0)), 1, cv2.LINE_AA)
    # Outline of the (squeezed) body.
    edge = cv2.Canny((pm * 255).astype(np.uint8), 60, 160).astype(np.float32) / 255.0
    streaks = np.maximum(streaks, edge * (1 - p))
    streaks = cv2.GaussianBlur(streaks, (0, 0), 1.2) * 1.6
    intensity = np.sin(np.pi * p) * (0.7 + 0.3 * rng.random())
    tint = np.array([255, 245, 225], np.float32)  # warm white (BGR)
    out = out + (streaks * intensity)[..., None] * tint * 0.9

    # 5) Brief whole-frame flash in the middle.
    flash = max(0.0, 1.0 - abs(p - 0.55) / 0.12) * 0.18
    out = out * (1 - flash) + 255 * flash
    return np.clip(out, 0, 255).astype(np.uint8)
