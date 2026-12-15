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


def _confident(mask):
    """The body tracker often reports only 50-70% certainty, even on a clear person.
    Treat anything likely to be you as fully you, so no see-through ghost is left."""
    return np.clip((mask - 0.12) * 3.0, 0, 1).astype(np.float32)


def _soft_cover(small_mask, size, grow=7, soften=7):
    """Enlarged, smooth-edged cover of the person area at full resolution."""
    W, H = size
    m = _confident(cv2.dilate(small_mask, np.ones((grow, grow), np.uint8)))
    m = cv2.GaussianBlur(m, (soften, soften), 0)
    # Upscale in two smooth steps so edges don't look blocky.
    m = cv2.GaussianBlur(cv2.resize(m, (W // 4, H // 4), interpolation=cv2.INTER_CUBIC), (5, 5), 0)
    return np.clip(cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR), 0, 1)


class Background:
    """Keeps an image of the empty room.

    * Captured at start-up while you step out of frame (best).
    * Then refreshed slowly wherever you are *not* standing, so lighting changes
      during the call are picked up.
    * Spots never seen without you are filled in by inpainting.
    """

    def __init__(self):
        self.plate = None       # float32 BGR, full resolution
        self.known = None       # float32 small 0..1: how much of each spot has been seen empty
        self._filled = None     # uint8 cache of the plate with holes filled
        self._age = 0
        self._g = None
        self._cap_sum = None    # capture accumulators
        self._cap_w = None
        self._prev_small = None  # for motion detection while learning
        self.captured = False    # True after a clean start-up capture: then the room is frozen

    @staticmethod
    def _free_weight(small_mask, size):
        """Smooth full-resolution weight: 1 = clearly not you, 0 = you or near you.
        Uses a wide safety margin and linear (not blocky) upscaling."""
        near = cv2.dilate(small_mask, np.ones((11, 11), np.uint8))
        w_small = np.clip(1.0 - near * 4.0, 0, 1).astype(np.float32)
        w_small = cv2.erode(w_small, np.ones((5, 5), np.uint8))
        return w_small, cv2.resize(w_small, size, interpolation=cv2.INTER_LINEAR)

    # ---- start-up capture: only pixels where you are NOT visible are used ----
    def begin_capture(self):
        self._cap_sum = self._cap_w = None

    def add_capture_frame(self, frame, small_mask):
        H, W = frame.shape[:2]
        _, wf = self._free_weight(small_mask, (W, H))
        if self._cap_sum is None:
            self._cap_sum = np.zeros((H, W, 3), np.float32)
            self._cap_w = np.zeros((H, W), np.float32)
        cv2.accumulateProduct(frame.astype(np.float32), cv2.merge([wf, wf, wf]), self._cap_sum)
        self._cap_w += wf

    def capture_coverage(self):
        """Share of the room seen without you so far (0..1)."""
        if self._cap_w is None:
            return 0.0
        return float((self._cap_w > 3).mean())

    def finish_capture(self):
        if self._cap_sum is None:
            return
        w = self._cap_w
        plate = self._cap_sum / np.maximum(w, 1e-3)[..., None]
        if self.plate is not None and self.plate.shape == plate.shape:
            # Keep what we already knew where the capture never saw the room.
            seen = np.clip(w / 3.0, 0, 1)[..., None]
            plate = plate * seen + self.plate * (1 - seen)
        self.plate = plate.astype(np.float32)
        known_cap = cv2.resize(np.clip(w / 3.0, 0, 1), SMALL, interpolation=cv2.INTER_AREA)
        self.known = known_cap if self.known is None else np.maximum(self.known, known_cap)
        self.captured = float((known_cap > 0.5).mean()) > 0.98
        self._filled = None
        self._cap_sum = self._cap_w = None

    # ---- slow learning during the call ----
    def update(self, frame, small_mask, rate=0.04):
        """Call every few frames while you are visible. Learns only spots that are
        clearly not you and not moving, so you never get baked into the room.
        After a clean start-up capture the room is frozen (brightness and colour are
        still matched live in fill()), so nothing of you can leak into it."""
        if self.captured:
            return
        H, W = frame.shape[:2]
        w_small, wf = self._free_weight(small_mask, (W, H))
        gray = cv2.cvtColor(cv2.resize(frame, SMALL, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if self._prev_small is not None:
            moving = cv2.dilate((cv2.absdiff(gray, self._prev_small) > 10).astype(np.uint8), np.ones((7, 7), np.uint8))
            w_small = w_small * (1 - moving)
            wf = wf * cv2.resize((1 - moving).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        self._prev_small = gray
        if self.plate is None or self.plate.shape[:2] != (H, W):
            self.plate = frame.astype(np.float32)
            self.known = (w_small > 0.99).astype(np.float32)
            self._filled = None
            return
        a = (wf * rate)
        self.plate += (frame.astype(np.float32) - self.plate) * cv2.merge([a, a, a])
        self.known = np.maximum(self.known, (w_small > 0.99).astype(np.float32) * np.minimum(1.0, self.known + 0.15))
        self._age += 6

    def _plate_filled(self):
        self._age += 1
        if self._filled is None or self._age > 60:
            self._age = 0
            plate = cv2.convertScaleAbs(self.plate)
            H, W = plate.shape[:2]
            hm = cv2.resize(cv2.GaussianBlur(1.0 - self.known, (9, 9), 0), (W, H), interpolation=cv2.INTER_LINEAR)
            if hm.max() > 0.05:
                # Spots never seen without you: fill smoothly from the surroundings.
                half = cv2.resize(plate, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
                holes = (cv2.resize(hm, (W // 2, H // 2)) > 0.3).astype(np.uint8) * 255
                filled = cv2.resize(cv2.inpaint(half, holes, 9, cv2.INPAINT_TELEA), (W, H), interpolation=cv2.INTER_LINEAR)
                hm = np.clip(hm * 1.4, 0, 1).astype(np.float32)
                plate = cv2.blendLinear(plate, filled, 1 - hm, hm)
            self._filled = plate
        return self._filled

    def has_full_room(self):
        return self.known is not None and float((self.known > 0.5).mean()) > 0.99

    def coverage(self):
        return 0.0 if self.known is None else float((self.known > 0.5).mean())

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
    m = _confident(cv2.resize(person_mask, (W, H), interpolation=cv2.INTER_AREA))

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
