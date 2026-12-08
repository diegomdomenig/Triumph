"""Print observed vs simulated balls around a frame range: dbg_volley.py FRAMES VOLLEYS idx k0 k1 [--square]"""
import json, sys
import numpy as np
import sim
from compare import parse_blocks, FRAME_MS
from frames_io import load_frames
fr = load_frames(sys.argv[1])
v = json.load(open(sys.argv[2]))[int(sys.argv[3])]
k0, k1 = int(sys.argv[4]), int(sys.argv[5])
ts = np.array([r["t"] for r in fr])
j = int(np.searchsorted(ts, v["t_launch"]))
phi = (ts[j] - v["t_launch"]) / FRAME_MS
p = sim.Params(round_corners="--square" not in sys.argv, speed=v["speed_px_ms"] * FRAME_MS)
res = sim.simulate(parse_blocks(v["blocks"]), v["launch_x"], v["balls"], v["angle_deg"], p, record=True, t_offset=1 - phi)
print("blocks", v["blocks"])
for fk, i, k in res.hits:
    if k0 - 5 <= fk <= k1: print("  hit frame", fk, "ball", i, k)
for k in range(k0, k1):
    obs = fr[j + k - 1]
    o = sorted((round(b[0]), round(b[1])) for b in obs["balls"] if b[1] < sim.LAUNCH_Y - 4)
    s = sorted((round(x), round(y)) for x, y in res.frames[k - 1] if y < sim.LAUNCH_Y - 4)
    print(k, obs["i"], "obs", o)
    print("        sim", s)
