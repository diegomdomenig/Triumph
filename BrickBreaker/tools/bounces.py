"""Track balls between frames and solve every clean bounce for its exact contact point.

usage: bounces.py FRAMES.jsonl [FRAMES.jsonl ...]
Prints residuals of wall / ceiling / block-face bounces against the geometry in sim.py,
which pins down the field and block coordinates to sub-pixel precision.
"""
import json
import sys

import numpy as np

import sim

SPEED = 35.12


def tracks_from(frames):
    """Greedy constant-velocity tracker. Returns list of tracks: [(frame_idx, x, y), ...]."""
    tracks, live = [], []
    for fi, r in enumerate(frames):
        tf = r["t"] / (1000.0 / 60.0)
        pts = [tuple(b) for b in r["balls"] if b[1] < sim.LAUNCH_Y - 30]
        used = set()
        nxt = []
        for tr in live:
            (f1, x1, y1, i1) = tr[-1]
            if i1 != fi - 1:
                continue
            dt = tf - f1
            if len(tr) >= 2:
                (f0, x0, y0, _) = tr[-2]
                px, py = x1 + (x1 - x0) * dt / (f1 - f0), y1 + (y1 - y0) * dt / (f1 - f0)
            else:
                px = py = None
            best, bd = None, 1e9
            for k, (x, y) in enumerate(pts):
                if k in used:
                    continue
                step = np.hypot(x - x1, y - y1)
                if abs(step - SPEED * dt) > 3.0:
                    continue
                d = np.hypot(x - px, y - py) if px is not None else 0.0
                if d < bd:
                    best, bd = k, d
            if best is not None:
                used.add(best)
                tr.append((tf, *pts[best], fi))
                nxt.append(tr)
            else:
                tracks.append(tr)
        for k, (x, y) in enumerate(pts):
            if k not in used:
                nxt.append([(tf, x, y, fi)])
        live = nxt
    tracks.extend(live)
    return [t for t in tracks if len(t) >= 6]


def segments(tr, tol=0.8):
    """Split a track into straight constant-velocity runs (indices)."""
    segs, s = [], 0
    for i in range(2, len(tr)):
        (ta, xa, ya, _), (tb, xb, yb, _), (tc, xc, yc, _) = tr[i - 2], tr[i - 1], tr[i]
        k = (tc - tb) / (tb - ta)
        if np.hypot((xc - xb) - (xb - xa) * k, (yc - yb) - (yb - ya) * k) > tol * 3:
            segs.append((s, i - 1))
            s = i - 1
    segs.append((s, len(tr) - 1))
    return segs


def fit(tr, a, b):
    f = np.array([p[0] for p in tr[a:b + 1]], float)
    x = np.array([p[1] for p in tr[a:b + 1]])
    y = np.array([p[2] for p in tr[a:b + 1]])
    A = np.vstack([f, np.ones_like(f)]).T
    (vx, x0), *_ = np.linalg.lstsq(A, x, rcond=None)
    (vy, y0), *_ = np.linalg.lstsq(A, y, rcond=None)
    return vx, x0, vy, y0


def main():
    events = []
    for path in sys.argv[1:]:
        from frames_io import load_frames
        frames = load_frames(path)
        for tr in tracks_from(frames):
            segs = segments(tr)
            for (a1, b1), (a2, b2) in zip(segs, segs[1:]):
                if b1 - a1 < 3 or b2 - a2 < 3 or b1 != a2:
                    continue
                vx1, x01, vy1, y01 = fit(tr, a1, b1 - 1 if b1 - a1 > 3 else b1)
                vx2, x02, vy2, y02 = fit(tr, a2 + 1 if b2 - a2 > 3 else a2, b2)
                # time of contact: where the two lines meet (least squares in x and y)
                M = np.array([[vx1 - vx2], [vy1 - vy2]])
                rhs = np.array([x02 - x01, y02 - y01])
                t = float(np.linalg.lstsq(M, rhs, rcond=None)[0][0])
                cx, cy = x01 + vx1 * t, y01 + vy1 * t
                miss = np.hypot(x01 + vx1 * t - (x02 + vx2 * t), y01 + vy1 * t - (y02 + vy2 * t))
                n = np.array([vx2 - vx1, vy2 - vy1])
                if np.linalg.norm(n) < 5:
                    continue
                n = n / np.linalg.norm(n)
                events.append((path[-12:], tr[a2][0], cx, cy, n[0], n[1], miss,
                               np.hypot(vx1, vy1), np.hypot(vx2, vy2), vx1, vy1, vx2, vy2, t))
    json.dump([[float(v) if not isinstance(v, str) else v for v in e] for e in events], open("../data/bounces.json", "w"))
    ev = np.array([e[2:] for e in events])
    print(len(events), "bounces; speed in/out median", np.median(ev[:, 5]), np.median(ev[:, 6]))
    cell, inset = sim.CELL, sim.INSET
    rows = {"wallL": [], "wallR": [], "ceil": [], "faceL": [], "faceR": [], "faceT": [], "faceB": [], "corner": []}
    for (src, fi, cx, cy, nx, ny, miss, s1, s2, *_rest) in events:
        if miss > 3:
            continue
        if abs(nx) > 0.985:
            if nx > 0 and cx < 60:
                rows["wallL"].append(cx)
            elif nx < 0 and cx > 1120:
                rows["wallR"].append(cx)
            else:
                # block side face: ball centre at block x-edge -/+ R
                if nx < 0:   # bounced off a left face
                    edge = cx + sim.R
                    c = round((edge - inset) / cell)
                    rows["faceL"].append(edge - (c * cell + inset))
                else:
                    edge = cx - sim.R
                    c = round((edge - inset - 160) / cell)
                    rows["faceR"].append(edge - (c * cell + inset + 160))
        elif abs(ny) > 0.985:
            if ny > 0 and cy < 560:
                rows["ceil"].append(cy)
            elif ny < 0:   # bounced off a top face
                edge = cy + sim.R
                r = round((edge - sim.GRID_Y0 - inset) / cell)
                rows["faceT"].append(edge - (sim.GRID_Y0 + r * cell + inset))
            else:
                edge = cy - sim.R
                r = round((edge - sim.GRID_Y0 - inset - 160) / cell)
                rows["faceB"].append(edge - (sim.GRID_Y0 + r * cell + inset + 160))
        else:
            rows["corner"].append((cx, cy, nx, ny))
    for k, v in rows.items():
        if k == "corner":
            continue
        v = np.array(v)
        if len(v):
            print(f"{k:6s} n={len(v):4d} median={np.median(v):8.2f} mean={v.mean():8.2f} p10={np.percentile(v,10):8.2f} p90={np.percentile(v,90):8.2f}")
    # corners: implied corner point = contact centre - R * n, offset from the nearest block corner
    offs = []
    for cx, cy, nx, ny in rows["corner"]:
        px, py = cx - sim.R * nx, cy - sim.R * ny
        # nearest block corner coordinates
        xs = [c * cell + inset + e for c in range(7) for e in (0, 160)]
        ys = [sim.GRID_Y0 + r * cell + inset + e for r in range(9) for e in (0, 160)]
        gx = min(xs, key=lambda v: abs(v - px))
        gy = min(ys, key=lambda v: abs(v - py))
        offs.append((px - gx, py - gy, np.hypot(cx - gx, cy - gy)))
    offs = np.array(offs)
    if len(offs):
        print("corner n=%d  implied corner offset dx med %.2f dy med %.2f ; centre-to-corner dist med %.2f p10 %.2f p90 %.2f" % (
            len(offs), np.median(offs[:, 0]), np.median(offs[:, 1]), np.median(offs[:, 2]),
            np.percentile(offs[:, 2], 10), np.percentile(offs[:, 2], 90)))


if __name__ == "__main__":
    main()
