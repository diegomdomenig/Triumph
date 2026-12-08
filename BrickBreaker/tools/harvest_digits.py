"""Collect digit glyphs from recordings, cluster them, and write a labelling sheet.

usage: harvest_digits.py OUT_DIR VIDEO [VIDEO ...]
Writes OUT_DIR/<kind>_clusters.json and OUT_DIR/<kind>_sheet.png; label clusters with label_digits.py.
"""
import json
import sys

import cv2
import numpy as np

import vision as V


def glyphs(frame):
    out = {"block": [], "score": [], "count": []}
    for r in range(0, V.ROWS - 1):
        for c in range(V.COLS):
            x0, y0, x1, y1 = V.cell_box(r, c)
            sub = frame[max(y0, 0):y1, x0:x1]
            if sub.shape[0] < V.BLOCK - 2:
                continue
            col = V._colored(sub)
            ring = np.concatenate([col[:12].ravel(), col[-12:].ravel(), col[:, :12].ravel(), col[:, -12:].ravel()])
            if ring.mean() < 0.5:
                continue
            for x, y, w, h, a, bm in V._components(V.white(sub[20:-20, 20:-20])):
                if h >= 25:
                    out["block"].append(bm)
    for x, y, w, h, a, bm in V._components(V.white(frame[180:380, 200:980])):
        if h >= 60:
            out["score"].append(bm)
    band = frame[1930:1996]
    for x, y, w, h, a, bm in V._components(band.min(axis=2) > 170, min_area=30):
        is_ball = 40 <= w <= 60 and 40 <= h <= 60 and a > 0.6 * w * h
        if not is_ball and 18 <= h <= 40:
            out["count"].append(bm)
    return out


def main():
    out_dir, videos = sys.argv[1], sys.argv[2:]
    pools = {"block": [], "score": [], "count": []}
    for v in videos:
        cap = cv2.VideoCapture(v)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for i in range(0, n, 45):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, f = cap.read()
            if not ok:
                break
            for k, gs in glyphs(f).items():
                pools[k].extend(gs)
    for kind, gs in pools.items():
        clusters = []  # [vec_sum, count, example_bitmap, aspect]
        for bm in gs:
            v = V.normalise(bm)
            asp = bm.shape[1] / bm.shape[0]
            best, bd = None, 1e9
            for cl in clusters:
                d = np.abs(cl[0] / cl[1] - v).mean()
                if d < bd and abs(cl[3] - asp) < 0.15:
                    best, bd = cl, d
            if best is not None and bd < 0.06:
                best[0] += v
                best[1] += 1
            else:
                clusters.append([v.copy(), 1, bm, asp])
        clusters.sort(key=lambda c: -c[1])
        tiles = []
        for i, (s, cnt, bm, asp) in enumerate(clusters):
            t = np.zeros((90, 70, 3), np.uint8)
            im = cv2.resize(bm.astype(np.uint8) * 255, (40, 60))
            t[5:65, 15:55] = im[..., None]
            cv2.putText(t, str(i), (2, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.putText(t, str(cnt), (40, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 200, 255), 1)
            tiles.append(t)
        while len(tiles) % 12:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i:i + 12]) for i in range(0, len(tiles), 12)])
        cv2.imwrite(f"{out_dir}/{kind}_sheet.png", sheet)
        json.dump([{"v": (c[0] / c[1]).tolist(), "n": c[1], "aspect": c[3]} for c in clusters],
                  open(f"{out_dir}/{kind}_clusters.json", "w"))
        print(kind, len(gs), "glyphs ->", len(clusters), "clusters")


if __name__ == "__main__":
    main()
