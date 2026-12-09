"""Screen reader for Triumph's Klondike (full-resolution 1178/1179 x 2556 iPhone frames).

Cards are recognised from their corner: the rank glyph at the top left and the suit glyph at
the top right, each matched against labelled examples in tools/glyphs.json (nearest
neighbour on a normalised bitmap). Colour comes from the ink. Cards in the waste fan that are
covered by the next card only show their rank, so for those the suit is None.
"""
import json
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GLYPHS = os.path.join(HERE, "glyphs.json")

COL_X0, COL_PITCH, CARD_W = 6, 168, 157     # tableau column i starts at COL_X0 + i * COL_PITCH
TAB_Y0 = 714                                # top of the first card in every column
DOWN_STEP = 36.7                            # face-down cards are stacked this far apart
RANK_DX, RANK_DY = 17, 14                   # rank glyph top-left, relative to the card's top-left
SUIT_DX = 86                                # suit glyph is this far right of the rank glyph
TOP_Y0, TOP_Y1 = 390, 460                   # band holding the corners of foundations and waste
FOUND_X0 = [10 + 168 * i for i in range(4)]  # foundation slots (left edges)
STOCK_X = (1014, 1171)
WASTE_X = (700, 1005)
NORM = (16, 24)

RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]


def _ink(region):
    """Dark or red glyph pixels; the green felt is not ink."""
    r = region.astype(int)
    felt = (r[..., 1] > r[..., 2] + 25) & (r[..., 1] > r[..., 0] + 25)
    return (r.min(axis=2) < 150) & ~felt


def _components(mask, min_area=30):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return [(int(x), int(y), int(w), int(h), lab[y:y + h, x:x + w] == k)
            for k, (x, y, w, h, a) in enumerate(st) if k and a >= min_area]


def _norm(bitmap):
    im = cv2.resize(bitmap.astype(np.uint8) * 255, NORM, interpolation=cv2.INTER_AREA)
    return (im.astype(np.float32) / 255.0).ravel()


def _colour(region, mask):
    ink = region[mask].astype(int)
    if len(ink) == 0:
        return None
    b, _, r = ink.mean(axis=0)
    return "red" if r - b > 60 else "black"


def glyph_at(img, x, y, w=62, h=60):
    """Bitmap and colour of the ink inside the box at (x, y): all glyph-sized components merged.
    Taller components (court card art) and thin lines (card edges) are ignored."""
    reg = img[y:y + h, x:x + w]
    m = _ink(reg)
    comps = [c for c in _components(m, min_area=8) if c[3] <= 58 and c[2] > 4]   # no card edges
    if not any(c[3] >= 20 for c in comps):
        return None, None
    x0 = min(c[0] for c in comps); y0 = min(c[1] for c in comps)
    x1 = max(c[0] + c[2] for c in comps); y1 = max(c[1] + c[3] for c in comps)
    sub = np.zeros((y1 - y0, x1 - x0), bool)
    for cx, cy, cw, ch, bm in comps:
        sub[cy - y0:cy - y0 + ch, cx - x0:cx - x0 + cw] |= bm
    return sub, _colour(reg, m)


MAX_DIST = 0.14       # nearest-neighbour distance above which a glyph is not trusted


def _rank_marks(img, x0, x1, y0, y1, across=False):
    """Rank glyphs in a strip: [(x, y)] of glyph tops, merging the two digits of 10.
    Ordered top to bottom, or left to right with `across`."""
    m = _ink(img[y0:y1, x0:x1])
    key = (lambda c: (c[0], c[1])) if across else (lambda c: (c[1], c[0]))
    comps = sorted((c for c in _components(m) if 38 <= c[3] <= 58 and 4 < c[2] <= 60), key=key)
    marks = []                                      # [x, y, w, h], merged for "10"
    for x, y, w, h, _ in comps:
        x, y = x + x0, y + y0
        if marks:
            px, py, pw, ph = marks[-1]
            one_zero = pw <= 24 and 0 <= x - (px + pw) < 10        # this is the "0" after a "1"
            zero_one = w <= 24 and 0 <= px - (x + w) < 10          # the "0" came first (sits higher)
            if abs(py - y) < 6 and (one_zero or zero_one):
                x0_ = min(px, x)
                marks[-1] = [x0_, min(py, y), max(px + pw, x + w) - x0_, max(ph, h)]
                continue
        marks.append([x, y, w, h])
    return [tuple(m) for m in marks]


class Reader:
    def __init__(self):
        self.g = Glyphs()

    def glyphs(self, img, mark, suit=True):
        """Rank and (optionally) suit bitmaps and colour for a rank mark (x, y, w, h)."""
        x, y, w, h = mark
        rb, colour = glyph_at(img, x - 1, y - 1, w=w + 2, h=h + 2)
        sb = None
        if suit:
            sx = x + SUIT_DX - 14 + (13 if w > 50 else 0)    # a "10" starts 13 px further left
            sb, colour = glyph_at(img, sx, y - 4, w=64, h=58)
        return rb, sb, colour

    def card(self, img, mark, suit=True):
        """Card for a rank mark: {'rank', 'suit' (None if not asked), 'colour', 'x', 'y'} or None.
        x, y is the top left of the rank glyph."""
        rb, sb, colour = self.glyphs(img, mark, suit)
        rank, d = self.g.classify("rank", rb)
        if rank is None or d > MAX_DIST:
            return None
        s = None
        if suit:
            s, d2 = self.g.classify("suit", sb)
            if s is None or d2 > MAX_DIST:
                return None
        return {"rank": rank, "suit": s, "colour": colour, "x": mark[0], "y": mark[1]}

    def column(self, img, i):
        """(face-down count, [face-up cards top to bottom]) or None if unreadable."""
        x0 = COL_X0 + i * COL_PITCH
        # A card face is a solid white block; card backs only have a thin light rim on top.
        # Look between the rank and suit glyphs, which is blank on every card's top strip.
        band = img[TAB_Y0 - 4:2150, x0 + 68:x0 + 98]
        white = (band.min(axis=2) > 200).mean(axis=1) > 0.9
        run = np.convolve(white.astype(int), np.ones(30, int), "valid") == 30
        rows = np.flatnonzero(run)
        if len(rows) == 0:
            dark = (band.max(axis=2) < 90).mean(axis=1) > 0.5
            return (0, []) if dark[:100].mean() < 0.3 else None    # an empty slot has a thin outline
        face_top = TAB_Y0 - 4 + rows[0]
        n_down = max(0, round((face_top - TAB_Y0) / DOWN_STEP))
        marks = _rank_marks(img, x0 + RANK_DX - 15, x0 + RANK_DX + 56, face_top, 2150)   # a 10 starts at x0 + 4
        up = []
        for mark in marks:
            c = self.card(img, mark)
            if c is None:
                continue                # big centre numeral / court card art, not a corner
            up.append(c)
        return n_down, up

    def waste_marks(self, img):
        """Rank marks of the waste fan, bottom to top (the top card's suit glyph dropped)."""
        marks = []
        for m in _rank_marks(img, WASTE_X[0], WASTE_X[1], TOP_Y0, TOP_Y1, across=True):
            if marks and abs(m[0] - marks[-1][0] - SUIT_DX - (13 if marks[-1][2] > 50 else 0)) < 12:
                continue
            marks.append(m)
        return marks

    def waste(self, img):
        """Waste fan, bottom to top. Covered cards have suit None."""
        marks = self.waste_marks(img)
        cards = []
        for k, mark in enumerate(marks):
            c = self.card(img, mark, suit=k == len(marks) - 1)
            if c is not None:
                cards.append(c)
        return cards

    def foundations(self, img):
        out = []
        for x0 in FOUND_X0:
            marks = _rank_marks(img, x0, x0 + 80, TOP_Y0, TOP_Y1)
            out.append(self.card(img, marks[0]) if marks else None)
        return out

    def stock_has_cards(self, img):
        reg = img[420:600, STOCK_X[0] + 20:STOCK_X[1] - 20].astype(int)
        return bool((reg.max(axis=2) < 70).mean() > 0.3)           # dark card back

    def read(self, img):
        return dict(columns=[self.column(img, i) for i in range(7)], waste=self.waste(img),
                    foundations=self.foundations(img), stock=self.stock_has_cards(img))


def name(c):
    return None if c is None else c["rank"] + (c["suit"] or ("r?" if c["colour"] == "red" else "b?"))


class Glyphs:
    """Nearest-neighbour classifier for rank and suit glyphs."""

    def __init__(self, path=GLYPHS):
        self.data = json.load(open(path)) if os.path.exists(path) else {"rank": [], "suit": []}

    def add(self, kind, label, bitmap):
        self.data[kind].append({"label": label, "v": [round(float(v), 3) for v in _norm(bitmap)]})

    def save(self, path=GLYPHS):
        json.dump(self.data, open(path, "w"))

    def classify(self, kind, bitmap):
        if bitmap is None or not self.data[kind]:
            return None, 1.0
        v = _norm(bitmap)
        best = min(self.data[kind], key=lambda d: np.abs(np.array(d["v"]) - v).mean())
        return best["label"], float(np.abs(np.array(best["v"]) - v).mean())
