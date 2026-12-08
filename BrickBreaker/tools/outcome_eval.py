"""Score a physics parameter set on volley outcomes across all recordings.

usage: outcome_eval.py [--radius R] [--ceiling Y] [--floor Y] [--noise DEG --samples K]
Reports per volley: board match, damage vs score delta, landing x error. With --noise, each
volley is re-simulated K times with random corner-normal perturbations and the share of runs
reproducing the observed board is reported (how predictable the volley is).
"""
import argparse
import json

import numpy as np

import sim
from compare import parse_blocks, shift_expected

FRAME_MS = 1000.0 / 60.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--radius", type=float, default=24.75)
    ap.add_argument("--ceiling", type=float, default=480.5)
    ap.add_argument("--floor", type=float, default=1971.0)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    tot = dict(n=0, board=0, dmg_err=[], land_err=[])
    for rec in ("rec1", "recA", "recB"):
        for v in json.load(open(f"../data/{rec}_volleys.json")):
            if "angle_deg" not in v or "next" not in v:
                continue
            p = sim.Params(radius=a.radius, ceiling=a.ceiling, floor_y=a.floor,
                           speed=v["speed_px_ms"] * FRAME_MS)
            res = sim.simulate(parse_blocks(v["blocks"]), v["launch_x"], v["balls"], v["angle_deg"], p)
            exp = shift_expected(res.blocks)
            got = {k: hp for k, hp in parse_blocks(v["next"]["blocks"]).items() if k[0] >= 2}
            ok = exp == got
            dsc = v["next"]["score"] - v["score"]
            le = (res.first_land_x or 0) - v["next"]["launch_x"]
            tot["n"] += 1
            tot["board"] += ok
            tot["dmg_err"].append(res.damage - dsc)
            tot["land_err"].append(le)
            if a.verbose:
                print(rec, v["pre_frame"], "n=%d" % v["balls"], "ok" if ok else "--", "dmg %d vs %d" % (res.damage, dsc), "land %+.1f" % le)
    d = np.array(tot["dmg_err"]); l = np.abs(np.array(tot["land_err"]))
    print(f"R={a.radius} ceil={a.ceiling} floor={a.floor}: board {tot['board']}/{tot['n']}  "
          f"dmg exact {np.sum(d == 0)}  |dmg err| median {np.median(np.abs(d)):.1f}  "
          f"land |err|<5: {np.sum(l < 5)}  median {np.median(l):.1f}")


if __name__ == "__main__":
    main()
