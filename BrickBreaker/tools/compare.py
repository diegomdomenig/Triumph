"""Replay recorded volleys in the simulator and compare with the video.

usage: compare.py FRAMES.jsonl VOLLEYS.json [--square] [--ceiling Y] [--verbose]
For each volley prints the frame where simulated and observed ball positions first diverge,
the damage vs score delta, and whether the post-volley board matches.
"""
import argparse
import json

import numpy as np

import sim

FRAME_MS = 1000.0 / 60.0


def parse_blocks(d):
    return {tuple(int(v) for v in k.split(",")): hp for k, hp in d.items()}


def shift_expected(post_blocks):
    """Board after the volley, as it should appear next turn (rows +1, new row at row 1 ignored)."""
    return {(r + 1, c): hp for (r, c), hp in post_blocks.items()}


def compare_volley(fr_by_t, v, p, verbose=False):
    blocks = parse_blocks(v["blocks"])
    # align: sim frame k ends at video time t_launch + (k - 1 + phi) frames, phi = phase of the
    # first video frame after launch
    t0 = v["t_launch"]
    phi = (v["first_obs_t"] - t0) / FRAME_MS
    res = sim.simulate(blocks, v["launch_x"], v["balls"], v["angle_deg"], p, record=True, t_offset=1.0 - phi)
    first_bad, worst, cnt = None, 0.0, 0
    for k, sim_pos in enumerate(res.frames, start=1):
        t = t0 + (k - 1 + phi) * FRAME_MS
        obs = fr_by_t(t)
        if obs is None:
            continue
        o = np.array([b for b in obs["balls"] if b[1] < sim.LAUNCH_Y - 4]).reshape(-1, 2)
        s = np.array([q for q in sim_pos if q[1] < sim.LAUNCH_Y - 4]).reshape(-1, 2)
        # interpolate sim to the observed frame's exact time
        dt = (obs["t"] - t) / FRAME_MS
        if len(o) == 0 or len(s) == 0:
            continue
        d = np.sqrt(((o[:, None, :] - s[None, :, :]) ** 2).sum(-1))
        e = d.min(axis=1)                     # each observed ball to nearest simulated
        m = float(np.median(e))
        mx = float(e.max())
        cnt += 1
        if mx > 40 and first_bad is None:
            first_bad = (k, obs["i"], round(mx, 1), len(o), len(s))
        worst = max(worst, m)
    nxt = v.get("next")
    board_ok = None
    if nxt:
        exp = shift_expected(res.blocks)
        got = {k: hp for k, hp in parse_blocks(nxt["blocks"]).items() if k[0] >= 2}
        board_ok = exp == got
        if verbose and not board_ok:
            diff = {k: (exp.get(k), got.get(k)) for k in set(exp) | set(got) if exp.get(k) != got.get(k)}
            print("   board diff (sim, video):", diff)
    out = {
        "frame": v["pre_frame"], "n": v["balls"], "ang": round(v["angle_deg"], 3),
        "first_bad": first_bad, "frames": cnt,
        "dmg": res.damage, "dscore": (nxt["score"] - v["score"]) if nxt else None,
        "board_ok": board_ok,
        "land": None if res.first_land_x is None else round(res.first_land_x, 1),
        "next_x": nxt["launch_x"] if nxt else None,
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames")
    ap.add_argument("volleys")
    ap.add_argument("--square", action="store_true")
    ap.add_argument("--ceiling", type=float, default=480.5)
    ap.add_argument("--radius", type=float, default=24.75)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--speed", type=float, default=None)
    ap.add_argument("--interval", type=float, default=6.0)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    from frames_io import load_frames
    fr = load_frames(a.frames)
    ts = np.array([r["t"] for r in fr])

    def by_t(t):
        k = int(np.searchsorted(ts, t))
        cands = [j for j in (k - 1, k) if 0 <= j < len(fr)]
        if not cands:
            return None
        j = min(cands, key=lambda j: abs(ts[j] - t))
        return fr[j] if abs(ts[j] - t) < 2.0 else None

    vols = json.load(open(a.volleys))
    for v in vols:
        if "angle_deg" not in v:
            print("skip (no angle)", v["pre_frame"])
            continue
        p = sim.Params(round_corners=not a.square, ceiling=a.ceiling, interval=a.interval, radius=a.radius,
                       speed=a.speed or v["speed_px_ms"] * FRAME_MS)
        k = int(np.searchsorted(ts, v["t_launch"]))
        v["first_obs_t"] = ts[k]
        print(compare_volley(by_t, v, p, a.verbose))


if __name__ == "__main__":
    main()
