"""Fit field / block geometry from solved bounce contact points (data/bounces.json from bounces.py).

Left faces:   cx = A + c * cw          (A = block_x0 - R)
Right faces:  cx = B + c * cw          (B = block_x0 + block_w + R)
Top faces:    cy = C + r * ch          (C = block_y0 - R)
Bottom faces: cy = D + r * ch          (D = block_y0 + block_h + R)
"""
import json

import numpy as np

import sim

ev = json.load(open("../data/bounces.json"))
R0 = 24.0
cw0, ch0 = sim.CELL, sim.CELL
x00, y00 = sim.INSET, sim.GRID_Y0 + sim.INSET

groups = {k: [] for k in ("wallL", "wallR", "ceil", "L", "R", "T", "B", "corner")}
for src, fi, cx, cy, nx, ny, miss, s1, s2, *_ in ev:
    if miss > 2.0:
        continue
    if abs(nx) > 0.99:
        if nx > 0 and cx < 60:
            groups["wallL"].append(cx)
        elif nx < 0 and cx > 1110:
            groups["wallR"].append(cx)
        elif nx < 0:
            c = round((cx + R0 - x00) / cw0)
            groups["L"].append((c, cx))
        else:
            c = round((cx - R0 - x00 - 160) / cw0)
            groups["R"].append((c, cx))
    elif abs(ny) > 0.99:
        if ny > 0 and cy < 560:
            groups["ceil"].append(cy)
        elif ny < 0:
            r = round((cy + R0 - y00) / ch0)
            groups["T"].append((r, cy))
        else:
            r = round((cy - R0 - y00 - 160) / ch0)
            groups["B"].append((r, cy))
    else:
        groups["corner"].append((cx, cy, nx, ny))

for k in ("wallL", "wallR", "ceil"):
    v = np.array(groups[k])
    if len(v):
        print(f"{k}: n={len(v)} median {np.median(v):.2f}  IQR {np.percentile(v,25):.2f}..{np.percentile(v,75):.2f}")


def joint_fit(g1, g2, label):
    """cx = a + i*pitch (g1), cx = b + i*pitch (g2) with shared pitch; robust (median-residual trimmed)."""
    rows, y = [], []
    for i, v in g1:
        rows.append([1, 0, i]); y.append(v)
    for i, v in g2:
        rows.append([0, 1, i]); y.append(v)
    if len(y) < 4:
        print(label, "too few", len(y))
        return None
    A, y = np.array(rows, float), np.array(y)
    keep = np.ones(len(y), bool)
    for _ in range(4):
        sol, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
        res = y - A @ sol
        mad = np.median(np.abs(res[keep])) + 1e-6
        keep = np.abs(res) < max(4 * mad, 0.6)
    print(f"{label}: a={sol[0]:.2f} b={sol[1]:.2f} pitch={sol[2]:.3f}  (b-a)={sol[1]-sol[0]:.2f}  kept {keep.sum()}/{len(y)}  rms {np.sqrt((res[keep]**2).mean()):.2f}")
    return sol


sx = joint_fit(groups["L"], groups["R"], "x faces")
sy = joint_fit(groups["T"], groups["B"], "y faces")

offs = []
for cx, cy, nx, ny in groups["corner"]:
    # find nearest block corner under the current model and report centre distance
    xs = [x00 + c * cw0 + e for c in range(7) for e in (0, 160)]
    ys = [y00 + r * ch0 + e for r in range(9) for e in (0, 160)]
    px, py = cx - R0 * nx, cy - R0 * ny
    gx = min(xs, key=lambda v: abs(v - px))
    gy = min(ys, key=lambda v: abs(v - py))
    offs.append(np.hypot(cx - gx, cy - gy))
if offs:
    offs = np.array(offs)
    print(f"corners: n={len(offs)} centre-to-corner median {np.median(offs):.2f}  IQR {np.percentile(offs,25):.2f}..{np.percentile(offs,75):.2f}")
