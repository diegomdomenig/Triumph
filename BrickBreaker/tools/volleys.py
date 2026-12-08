"""Split per-frame extraction into volleys: volleys.py FRAMES.jsonl OUT.json

For each volley: pre-state (blocks, launcher x, ball count, score) from the last clean aim
frame, the launch direction fitted to the first ball's straight flight, the frame range,
and the post-state score / blocks from the next aim phase.
"""
import json
import math
import sys

import numpy as np

LAUNCH_Y = 1962.3


def load(path):
    from frames_io import load_frames
    return load_frames(path)


def clean(r):
    return r["bad"] <= 0.09 and -1 not in r["blocks"].values()


def flying(r):
    return any(b[1] < LAUNCH_Y - 4 for b in r["balls"])


def volley_runs(fr, gap=4):
    """Maximal runs of frames with balls in flight (short gaps bridged)."""
    runs, s, last = [], None, None
    for k, r in enumerate(fr):
        if flying(r):
            if s is None:
                s = k
            elif k - last > gap:
                runs.append((s, last))
                s = k
            last = k
    if s is not None:
        runs.append((s, last))
    return [r for r in runs if r[1] - r[0] > 10]


def pre_state(fr, lo, hi):
    """Last frame in [lo, hi) that is clean, launcher-readable and identical to its 8 predecessors."""
    for k in range(hi - 1, lo + 8, -1):
        r = fr[k]
        if not clean(r) or r["launcher"][1] is None or r["launcher"][0] is None:
            continue
        if all(fr[k - d]["blocks"] == r["blocks"] and fr[k - d]["launcher"][1] == r["launcher"][1]
               for d in range(1, 9)):
            return k
    return None


def first_flight(fr, start, lx):
    """Positions of the first ball for frames after start until it deviates from a straight line."""
    pts = []
    for r in fr[start:start + 60]:
        flying = [b for b in r["balls"] if b[1] < LAUNCH_Y - 3]
        if not flying:
            if pts:
                break
            continue
        # first ball = the one farthest from the launcher
        b = max(flying, key=lambda p: (p[0] - lx) ** 2 + (p[1] - LAUNCH_Y) ** 2)
        if (b[0] - lx) ** 2 + (b[1] - LAUNCH_Y) ** 2 < 110 ** 2:
            continue                      # still overlapping the launcher ball: centroid is biased
        pts.append((r["t"], b[0], b[1]))
    return pts


def fit_line(pts, lx):
    """Fit constant-velocity straight motion from (lx, LAUNCH_Y); stop at the first kink."""
    best = None
    for n in range(3, len(pts) + 1):
        t = np.array([p[0] for p in pts[:n]])
        x = np.array([p[1] for p in pts[:n]])
        y = np.array([p[2] for p in pts[:n]])
        A = np.vstack([t, np.ones_like(t)]).T
        (vx, x0), rx, *_ = np.linalg.lstsq(A, x, rcond=None)
        (vy, y0), ry, *_ = np.linalg.lstsq(A, y, rcond=None)
        res = np.sqrt(((A @ [vx, x0] - x) ** 2 + (A @ [vy, y0] - y) ** 2).max())
        if res > 2.5:
            break
        best = (vx, vy, x0, y0, n, res)
    return best


def main():
    fr = load(sys.argv[1])
    runs = volley_runs(fr)
    volleys = []
    prev_end = 0
    for a, b in runs:
        k = pre_state(fr, prev_end, a)
        prev_end = b
        if k is None:
            continue
        pre = fr[k]
        lx, cnt = pre["launcher"]
        v = {"pre_frame": pre["i"], "start": fr[a]["i"], "end": fr[b]["i"],
             "launch_x": lx, "balls": cnt, "score": pre["score"], "blocks": pre["blocks"]}
        pts = first_flight(fr, a, lx)
        fit = fit_line(pts, lx) if len(pts) >= 3 else None
        if fit:
            vx, vy, x0, y0, m, res = fit
            t0 = (LAUNCH_Y - y0) / vy
            v.update({"angle_deg": math.degrees(math.atan2(-vy, vx)), "speed_px_ms": math.hypot(vx, vy),
                      "t_launch": t0, "line_pts": m, "line_res": res,
                      "line_miss_x": float(x0 + vx * t0 - lx)})
        volleys.append(v)
    for v, w in zip(volleys, volleys[1:]):
        v["next"] = {"score": w["score"], "blocks": w["blocks"], "launch_x": w["launch_x"], "balls": w["balls"]}
    json.dump(volleys, open(sys.argv[2], "w"), indent=1)
    for v in volleys:
        nx = v.get("next", {})
        print(v["pre_frame"], v["start"], v["end"], "n=%s" % v["balls"], v["score"], "->", nx.get("score"), "n'=%s" % nx.get("balls"),
              "x=%.1f->%s" % (v["launch_x"], nx.get("launch_x")),
              "ang %.3f spd %.4f res %.2f missx %.1f pts %s" % (v.get("angle_deg", float("nan")), v.get("speed_px_ms", float("nan")),
                                                     v.get("line_res", -1), v.get("line_miss_x", -1), v.get("line_pts")),
              "nblk", len(v["blocks"]))


if __name__ == "__main__":
    main()
