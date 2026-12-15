"""Person segmentation, empty-room background and the teleport effect.

Speed notes: masks are processed at low resolution (256×144) and only scaled up
for the final blend; blending uses OpenCV's C++ routines instead of NumPy maths;
the teleport effect is drawn at half resolution.
"""
import cv2
import mediapipe as mp
import numpy as np

SMALL = (256, 144)  # (w, h) working size for masks


class Segmenter:
    """Person mask using MediaPipe Selfie Segmentation (landscape model)."""

    def __init__(self):
        self.seg = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)
        self.prev = None

    def mask(self, frame_bgr):
        """Returns (full_res_mask, small_mask), both float32 0..1."""
        H, W = frame_bgr.shape[:2]
        small = cv2.resize(frame_bgr, SMALL, interpolation=cv2.INTER_AREA)
        res = self.seg.process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        m = res.segmentation_mask
        m = np.zeros((SMALL[1], SMALL[0]), np.float32) if m is None else m.astype(np.float32)
        # Smooth over time to avoid flicker at the edges.
        self.prev = m if self.prev is None else cv2.addWeighted(m, 0.6, self.prev, 0.4, 0)
        return cv2.resize(self.prev, (W, H), interpolation=cv2.INTER_LINEAR), self.prev

    def close(self):
        self.seg.close()


def _soft_cover(small_mask, size, grow=7, soften=9):
    """Enlarged, soft-edged version of the person area at full resolution."""
    k = np.ones((grow, grow), np.uint8)
    m = cv2.GaussianBlur(cv2.dilate(small_mask, k), (soften, soften), 0)
    return cv2.resize(m, size, interpolation=cv2.INTER_LINEAR)


class Background:
    """Keeps an image of the empty room.

    * Captured at start-up while you step out of frame (best).
    * Then refreshed slowly wherever you are *not* standing, so lighting changes
      during the call are picked up.
    * Spots never seen without you are filled in by inpainting.
    """

    def __init__(self):
        self.plate = None       # float32 BGR, full resolution
        self.known = None       # uint8 small: 1 where the empty room has been seen
        self._filled = None     # uint8 cache of the plate with holes filled
        self._age = 0
        self._g = None

    def capture(self, frames):
        stack = np.stack([f for f in frames])
        self.plate = np.median(stack, axis=0).astype(np.float32)
        self.known = np.ones((SMALL[1], SMALL[0]), np.uint8)
        self._filled = None

    def update(self, frame, small_mask, rate=0.2):
        """Call every few frames while you are visible."""
        H, W = frame.shape[:2]
        free_small = (cv2.dilate(small_mask, np.ones((9, 9), np.uint8)) < 0.1).astype(np.uint8)
        if self.plate is None or self.plate.shape[:2] != (H, W):
            self.plate = frame.astype(np.float32)
            self.known = free_small.copy()
            self._filled = None
            return
        free = cv2.resize(free_small, (W, H), interpolation=cv2.INTER_NEAREST)
        cv2.accumulateWeighted(frame, self.plate, rate, mask=free)
        self.known = np.maximum(self.known, free_small)
        self._age += 6

    def _plate_filled(self):
        self._age += 1
        if self._filled is None or self._age > 60:
            self._age = 0
            plate = cv2.convertScaleAbs(self.plate)
            holes_small = ((1 - self.known) * 255).astype(np.uint8)
            if holes_small.any():
                H, W = plate.shape[:2]
                half = cv2.resize(plate, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
                holes = cv2.resize(holes_small, (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
                filled = cv2.resize(cv2.inpaint(half, holes, 7, cv2.INPAINT_TELEA), (W, H))
                hm = cv2.resize(cv2.GaussianBlur(holes_small, (7, 7), 0), (W, H)).astype(np.float32) / 255
                plate = cv2.blendLinear(plate, filled, 1 - hm, hm)
            self._filled = plate
        return self._filled

    def has_full_room(self):
        return self.known is not None and float(self.known.mean()) > 0.995

    def _gain(self, frame, small_mask, plate):
        """Webcams change brightness and colour on their own. Match the saved room
        to the live picture using the areas where you are not standing."""
        f = cv2.resize(frame, SMALL, interpolation=cv2.INTER_AREA)
        p = cv2.resize(plate, SMALL, interpolation=cv2.INTER_AREA)
        free = small_mask < 0.2
        if free.sum() < 400:
            return self._g if self._g is not None else np.ones(3, np.float32)
        g = (f[free].mean(axis=0) + 1) / (p[free].mean(axis=0) + 1)
        g = np.clip(g, 0.6, 1.6).astype(np.float32)
        self._g = g if self._g is None else 0.8 * self._g + 0.2 * g
        return self._g

    def fill(self, frame, small_mask):
        """Live frame with the person replaced by the empty room."""
        if self.plate is None:
            return frame
        H, W = frame.shape[:2]
        plate = self._plate_filled()
        g = self._gain(frame, small_mask, plate)
        plate = cv2.multiply(plate, (float(g[0]), float(g[1]), float(g[2]), 0.0))
        m = _soft_cover(small_mask, (W, H))
        return cv2.blendLinear(frame, plate, 1.0 - m, m)


def teleport_frame(frame, person_mask, empty, p, rng):
    """Blend between you (p=0) and the empty room (p=1) with a teleport effect.

    The body squeezes into a bright vertical line, with flickering streaks and an
    outline glow, then vanishes. Played backwards it brings you back.
    Drawn at half resolution for speed, then scaled up.
    """
    if p <= 0:
        return frame
    if p >= 1:
        return empty
    FH, FW = frame.shape[:2]
    W, H = FW // 2, FH // 2
    fr = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
    em = cv2.resize(empty, (W, H), interpolation=cv2.INTER_AREA)
    m = cv2.resize(person_mask, (W, H), interpolation=cv2.INTER_AREA)

    ys, xs = np.where(m > 0.5)
    if len(xs) < 30:
        return cv2.addWeighted(frame, 1 - p, empty, p, 0)
    cx = float(np.median(xs))
    y0, y1 = int(ys.min()), int(ys.max())

    # 1) Squeeze the person horizontally towards their centre line.
    squeeze = max(0.04, 1.0 - 0.96 * (p ** 1.6))
    M = np.float32([[squeeze, 0, cx * (1 - squeeze)], [0, 1, 0]])
    person = cv2.warpAffine(fr, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    pm = cv2.warpAffine(m, M, (W, H), flags=cv2.INTER_LINEAR)

    # 2) Vertical smear, growing as the effect progresses.
    k = 1 + int(30 * p)
    if k > 1:
        person = cv2.blur(person, (1, k))
        pm = cv2.blur(pm, (1, k))

    # 3) Brighten (energy) and fade out.
    glow = 1.0 + 0.55 * np.sin(np.pi * min(1.0, p * 1.15))
    person = cv2.convertScaleAbs(person, alpha=glow, beta=18 * p)
    alpha = np.ascontiguousarray(pm * (1.0 - p ** 2.2), dtype=np.float32)
    out = cv2.blendLinear(person, em, alpha, 1.0 - alpha).astype(np.float32)

    # 4) Thin flickering vertical streaks over the body area, plus the body outline.
    streaks = np.zeros((H, W), np.float32)
    half = max(3, int((xs.max() - xs.min()) * 0.55 * squeeze))
    n = int(14 * (1 - abs(0.5 - p) * 1.2)) + 3
    for _ in range(n):
        x = int(cx + rng.normal(0, half * 0.6))
        if 0 <= x < W:
            top = max(0, y0 - int(rng.uniform(0, 40)))
            bot = min(H - 1, y1 + int(rng.uniform(0, 20)))
            cv2.line(streaks, (x, top), (x, bot), float(rng.uniform(0.35, 1.0)), 1, cv2.LINE_AA)
    edge = cv2.Canny((pm * 255).astype(np.uint8), 60, 160).astype(np.float32) / 255.0
    streaks = np.maximum(streaks, edge * (1 - p))
    streaks = cv2.GaussianBlur(streaks, (0, 0), 0.8) * 1.6
    intensity = float(np.sin(np.pi * p) * (0.7 + 0.3 * rng.random()))
    out += cv2.merge([streaks * (intensity * 230), streaks * (intensity * 220), streaks * (intensity * 200)])

    # 5) Brief whole-frame flash in the middle.
    flash = max(0.0, 1.0 - abs(p - 0.55) / 0.12) * 0.18
    if flash > 0:
        out = out * (1 - flash) + 255 * flash
    out = cv2.convertScaleAbs(out)
    return cv2.resize(out, (FW, FH), interpolation=cv2.INTER_LINEAR)
