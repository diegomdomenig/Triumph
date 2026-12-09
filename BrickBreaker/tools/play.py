"""Play BrickBreaker on a connected iPhone: read the board from the WDA stream, solve, shoot.

usage: play.py [--depth 1|2] [--turns N] [--log DIR]
Needs WebDriverAgent running (phone/start.sh) and the game waiting for the first shot.
Run from the BrickBreaker folder or tools/; `brick` must be built (cargo build --release).
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "phone"))
from control import Control  # noqa: E402
from wda import Phone  # noqa: E402

import read_screen  # noqa: E402
import vision as V  # noqa: E402

BRICK = os.path.join(HERE, "..", "target", "release", "brick")
LAUNCH_Y = 1962.3

# Aim mapping, measured on an iPhone 15 Pro (1179 px wide): press on the ball and pull back.
# The game takes the shot direction from the finger towards a fixed point (AIM_X, AIM_Y), not
# from the ball, with vertical finger movement scaled by AIM_K. It shows no aim line (and does
# not shoot) below ~14.5 deg from horizontal; the solver's min_angle_deg is 15.
AIM_X, AIM_Y, AIM_K = 589.0, 1869.7, 0.848
PULL = 450                      # px from the anchor; any length works


def finger_for(angle_deg):
    r = math.radians(angle_deg)
    return AIM_X - PULL * math.cos(r), AIM_Y + PULL * math.sin(r) / AIM_K


def wait_aim(phone, timeout=120.0):
    """Wait for the aim phase and return (frame, position).

    Needs two equal reads 0.25 s apart with the field pixels unchanged in between: a new row
    slides in for a while after the balls land, and a sliding row reads as no blocks at all."""
    t_end = time.time() + timeout
    last = last_field = None
    while time.time() < t_end:
        img, _ = phone.frame()
        lx, n = V.read_launcher(img)
        flying = [b for b in V.read_balls(img) if b[1] < LAUNCH_Y - 40]     # skip the launcher ball
        if lx is None or not n or flying:
            last = None
            time.sleep(0.1)
            continue
        try:
            pos = read_screen.read_frame(img)
        except SystemExit:
            last = None
            time.sleep(0.1)
            continue
        field = img[V.FIELD_TOP:V.FIELD_BOTTOM].astype(np.int16)
        if last is not None and pos == last and np.abs(field - last_field).mean() < 0.5:
            return img, pos
        last, last_field = pos, field
        time.sleep(0.25)
    return None, None


def solve(pos, depth):
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(pos, f)
    try:
        out = subprocess.check_output([BRICK, "solve", f.name, "--json", "--depth", str(depth)],
                                      cwd=os.path.join(HERE, ".."))
    finally:
        os.unlink(f.name)
    return json.loads(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=1)
    ap.add_argument("--turns", type=int, default=10 ** 9)
    ap.add_argument("--log", help="save the frame and position of every turn here")
    args = ap.parse_args()
    if args.log:
        os.makedirs(args.log, exist_ok=True)

    phone, ctl = Phone(), Control()
    turn = 0
    while turn < args.turns:
        img, pos = wait_aim(phone)
        if pos is None:
            print("no aim phase for 120 s; game over?")
            break
        if ctl.checkpoint():
            continue                 # the player took a turn or more: wait for the aim phase again
        turn += 1
        t0 = time.time()
        sol = solve(pos, args.depth)
        angle = sol["angle_deg"]
        fx, fy = finger_for(angle)
        phone.gesture([(pos["launch_x"], LAUNCH_Y, 0), (fx, fy, 250), (fx, fy, 150)])
        print(f"turn {turn:3}  score {pos['score']}  balls {pos['balls']:3}  blocks {len(pos['blocks']):2}  "
              f"angle {angle:6.2f}  solve {sol['ms']:5.0f} ms  total {1000 * (time.time() - t0):5.0f} ms",
              flush=True)
        if args.log:
            cv2.imwrite(os.path.join(args.log, f"turn{turn:03}.png"), img)
            json.dump(dict(pos, angle=angle), open(os.path.join(args.log, f"turn{turn:03}.json"), "w"))
        time.sleep(1.0)          # let the launcher label disappear before looking for the next aim


if __name__ == "__main__":
    main()
