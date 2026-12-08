"""For bounces near block corners, compare round-corner vs square-corner predictions.

usage: corners.py   (reads data/bounces.json and the frame files for block positions)
"""
import json
import math

import numpy as np

import sim
from frames_io import load_frames

ev = json.load(open("../data/bounces.json"))
frames = {}


def get_frames(src):
    for name in ("rec1", "recA", "recB"):
        if src.endswith(name + ".jsonl"):
            if name not in frames:
                frames[name] = load_frames(f"../data/{name}.jsonl")
            return frames[name]


def ang(vx, vy):
    return math.degrees(math.atan2(vy, vx))


def angdiff(a, b):
    d = (a - b + 180) % 360 - 180
    return abs(d)


R = 24.75
p = sim.Params()
rows = []
for src, fi, cx, cy, nx, ny, miss, s1, s2, vx1, vy1, vx2, vy2, t in ev:
    if miss > 2.5:
        continue
    fr = get_frames(src)
    ft = np.array([r["t"] for r in fr]) / (1000 / 60)
    k = int(np.argmin(abs(ft - t)))
    blocks = fr[k]["blocks"]
    if not blocks:
        continue
    # nearest block (by distance from contact centre to its box)
    best = None
    for key in blocks:
        r_, c_ = (int(v) for v in key.split(","))
        x0, y0, x1, y1 = sim.block_rect(r_, c_, p)
        qx, qy = min(max(cx, x0), x1), min(max(cy, y0), y1)
        d = math.hypot(cx - qx, cy - qy)
        if best is None or d < best[0]:
            best = (d, (x0, y0, x1, y1), key)
    d, (x0, y0, x1, y1), key = best
    if d > 40:
        continue          # wall / ceiling bounce
    # how far beyond the face span is the contact centre (corner zone if > 0 on both)
    ox = max(x0 - cx, 0, cx - x1)
    oy = max(y0 - cy, 0, cy - y1)
    if ox <= 0 and oy <= 0:
        continue
    in_ang = ang(vx1, vy1)
    out_ang = ang(vx2, vy2)
    # square-corner prediction: flip the component of the face entered (the larger overlap axis)
    sq = []
    sq.append(ang(-vx1, vy1))
    sq.append(ang(vx1, -vy1))
    sq.append(ang(-vx1, -vy1))
    sq_err = min(angdiff(out_ang, a) for a in sq)
    # round prediction: normal from nearest corner to contact centre
    qx, qy = min(max(cx, x0), x1), min(max(cy, y0), y1)
    nxr, nyr = cx - qx, cy - qy
    n = math.hypot(nxr, nyr)
    nxr, nyr = nxr / n, nyr / n
    dot = vx1 * nxr + vy1 * nyr
    rx, ry = vx1 - 2 * dot * nxr, vy1 - 2 * dot * nyr
    rd_err = angdiff(out_ang, ang(rx, ry))
    rows.append((src[-10:-6], round(t, 1), key, round(ox, 1), round(oy, 1), round(d, 1), round(sq_err, 1), round(rd_err, 1)))

print("src   t   block  beyond_x beyond_y dist  err_square err_round")
for r in sorted(rows, key=lambda r: max(r[3], r[4])):
    print(*r)
