"""Screen reader for the BrickBreaker game (full-resolution 1180x2556 iPhone frames).

Reads blocks + HP, balls in flight, the launcher position and ball count, and the score.
Digits are classified by nearest-neighbour match against templates in tools/digits/.
"""
import json
import os

import cv2
import numpy as np

W, H = 1180, 2556
COLS = 7
CELL = W / COLS                 # 168.571 px
FIELD_TOP = 480                 # white separator line above the field
FIELD_BOTTOM = 1996             # separator line below the launcher
ROW0_Y = 479.0                  # top of grid row 0 (blocks are drawn 160 px tall from here)
ROWS = 9                        # rows 0..8; the launcher row is 8
BLOCK = 160                     # drawn block size
BALL_D = 48

HERE = os.path.dirname(os.path.abspath(__file__))
DIGIT_DIR = os.path.join(HERE, "digits")
NORM = (16, 24)                 # normalised digit bitmap (w, h)


def cell_box(r, c):
    x0 = c * CELL + (CELL - BLOCK) / 2
    y0 = ROW0_Y + r * CELL
    return int(round(x0)), int(round(y0)), int(round(x0 + BLOCK)), int(round(y0 + BLOCK))


def _colored(bgr):
    """Mask of saturated reddish/orange/brown border pixels."""
    b, g, r = bgr[..., 0].astype(int), bgr[..., 1].astype(int), bgr[..., 2].astype(int)
    return (r > 70) & (r - b > 40) & (r - g > 25)


def _components(mask, min_area=20):
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    out = []
    for k in range(1, n):
        x, y, w, h, a = (int(v) for v in st[k])
        if a >= min_area:
            out.append((x, y, w, h, a, lab[y:y + h, x:x + w] == k))
    return out


def normalise(bitmap):
    im = cv2.resize(bitmap.astype(np.uint8) * 255, NORM, interpolation=cv2.INTER_AREA)
    return (im.astype(np.float32) / 255.0).ravel()


class DigitReader:
    def __init__(self, kind):
        self.kind = kind
        self.vecs, self.labels = [], []
        path = os.path.join(DIGIT_DIR, f"{kind}.json")
        if os.path.exists(path):
            for d in json.load(open(path)):
                self.vecs.append(np.array(d["v"], dtype=np.float32))
                self.labels.append(d["label"])
        self.mat = np.array(self.vecs) if self.vecs else None

    def classify(self, bitmap, aspect):
        v = normalise(bitmap)
        if self.mat is None:
            return None, 1e9
        d = np.abs(self.mat - v).mean(axis=1)
        # aspect ratio separates "1" from the rest cheaply
        k = int(np.argmin(d))
        return self.labels[k], float(d[k])

    def read_number(self, white_mask, min_h):
        comps = [c for c in _components(white_mask) if c[3] >= min_h]
        comps.sort(key=lambda c: c[0])
        digits, worst = [], 0.0
        for x, y, w, h, a, bm in comps:
            lab, dist = self.classify(bm, w / h)
            digits.append(lab)
            worst = max(worst, dist)
        if not digits or any(d is None for d in digits):
            return None, comps, worst
        return int("".join(str(d) for d in digits)), comps, worst


_readers = {}


def reader(kind):
    if kind not in _readers:
        _readers[kind] = DigitReader(kind)
    return _readers[kind]


def white(img, thr=170):
    return img.min(axis=2) > thr


def read_blocks(frame):
    """Return {(r, c): {"hp": int|None, "dist": float}} for rows 0..7."""
    out = {}
    for r in range(0, ROWS - 1):
        for c in range(COLS):
            x0, y0, x1, y1 = cell_box(r, c)
            sub = frame[max(y0, 0):y1, x0:x1]
            if sub.shape[0] < BLOCK - 2:
                continue
            col = _colored(sub)
            # border ring: outer 12 px strip on each side
            ring = np.concatenate([col[:12].ravel(), col[-12:].ravel(), col[:, :12].ravel(), col[:, -12:].ravel()])
            if ring.mean() < 0.5:
                continue
            inner = white(sub[20:-20, 20:-20])
            hp, comps, dist = reader("block").read_number(inner, min_h=25)
            out[(r, c)] = {"hp": hp, "dist": dist, "n": len(comps)}
    return out


def read_balls(frame):
    """Centres of ball-shaped white blobs inside the field."""
    g = frame[FIELD_TOP + 1:FIELD_BOTTOM].min(axis=2)
    m = g > 170
    balls = []
    for x, y, w, h, a, bm in _components(m, min_area=200):
        if 40 <= w <= 56 and 40 <= h <= 56 and abs(w - h) <= 6 and a > 0.68 * w * h:
            ys, xs = np.nonzero(bm)
            balls.append((x + xs.mean(), y + ys.mean() + FIELD_TOP + 1))
        elif w > 56 or h > 56:
            # merged balls: report bbox centre with a flag via negative size marker
            if a > 0.5 * w * h and max(w, h) < 140 and min(w, h) >= 40:
                ys, xs = np.nonzero(bm)
                balls.append((x + xs.mean(), y + ys.mean() + FIELD_TOP + 1))
    return balls


def read_score(frame):
    sub = white(frame[180:380, 200:980])
    return reader("score").read_number(sub, min_h=60)[0]


_DISC = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (34, 34))


def launcher_parts(frame):
    """Split the floor band into resting balls and the ball-count glyphs.

    The count label touches the launcher ball, so balls are isolated with a morphological
    opening (thin digit strokes vanish, discs survive). Returns (ball_xs, glyphs) where glyphs
    are (x_centre, bitmap) for text components.
    """
    band = frame[1925:1996]
    m = (band.min(axis=2) > 170).astype(np.uint8)
    discs = cv2.morphologyEx(m, cv2.MORPH_OPEN, _DISC)
    ball_xs = []
    cut = np.zeros_like(m)
    for x, y, w, h, a, bm in _components(discs, min_area=300):
        n = max(1, int(round(w / BALL_D)))          # overlapping resting balls
        ys, xs = np.nonzero(bm)
        cx, cy = x + xs.mean(), y + ys.mean()
        ball_xs.append((cx, n))
        if n == 1:
            cv2.circle(cut, (int(round(cx)), int(round(cy))), 25, 1, -1)
        else:
            cut[y:y + h, x:x + w] |= bm.astype(np.uint8)
    text_mask = m.astype(bool) & ~cut.astype(bool)
    glyphs = [(x + w / 2, bm) for x, y, w, h, a, bm in _components(text_mask, min_area=30) if 30 <= h <= 52]
    return ball_xs, glyphs


def read_launcher(frame):
    """Launcher ball x and the ball-count label (None, None if not in the aim phase)."""
    ball_xs, glyphs = launcher_parts(frame)
    if len(ball_xs) != 1 or not glyphs:
        return None, None
    bx = ball_xs[0][0]
    near = sorted((g for g in glyphs if abs(g[0] - bx) < 130), key=lambda g: g[0])
    if not near:
        return bx, None
    digits = []
    for gx, bm in near:
        lab, dist = reader("count").classify(bm, 0)
        if lab is not None and dist <= 0.08:      # crescents left over from the ball cut fail this
            digits.append(lab)
    if not digits:
        return bx, None
    return bx, int("".join(str(d) for d in digits))
