"""How well does a noisy-physics ensemble cover what actually happened?

For each recorded volley, simulate K times with random corner-normal noise and report the
observed damage's percentile within the predicted damage distribution, and the share of runs that
reproduce the observed board exactly.
"""
import argparse
import json
import random

import numpy as np

import sim
from compare import parse_blocks, shift_expected

FRAME_MS = 1000.0 / 60.0

ap = argparse.ArgumentParser()
ap.add_argument("--noise", type=float, default=3.0)
ap.add_argument("--samples", type=int, default=40)
ap.add_argument("--radius", type=float, default=24.5)
a = ap.parse_args()
rng = random.Random(1)
pct, boards, inside = [], [], 0
for rec in ("rec1", "recA", "recB"):
    for v in json.load(open(f"../data/{rec}_volleys.json")):
        if "angle_deg" not in v or "next" not in v:
            continue
        p = sim.Params(radius=a.radius, corner_noise_deg=a.noise, speed=v["speed_px_ms"] * FRAME_MS)
        dsc = v["next"]["score"] - v["score"]
        got = {k: hp for k, hp in parse_blocks(v["next"]["blocks"]).items() if k[0] >= 2}
        dm, bm = [], 0
        for _ in range(a.samples):
            res = sim.simulate(parse_blocks(v["blocks"]), v["launch_x"], v["balls"], v["angle_deg"], p, rng=rng)
            dm.append(res.damage)
            bm += shift_expected(res.blocks) == got
        dm = np.array(dm)
        q = (np.sum(dm < dsc) + 0.5 * np.sum(dm == dsc)) / len(dm)
        lo, hi = np.percentile(dm, 10), np.percentile(dm, 90)
        inside += lo <= dsc <= hi
        pct.append(q)
        boards.append(bm / a.samples)
        print(f"{rec} {v['pre_frame']:5d} n={v['balls']:2d} obs {dsc:4d}  pred median {np.median(dm):6.1f} p10-p90 {lo:5.0f}-{hi:5.0f}  pct {q:.2f}  board-match {bm}/{a.samples}")
print(f"noise={a.noise}: observed inside p10-p90 in {inside}/{len(pct)}; mean board-match {np.mean(boards):.2f}; percentile spread (ideal uniform) mean {np.mean(pct):.2f}")
