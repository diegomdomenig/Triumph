"""Read a game screenshot (aim phase) into a position JSON for `brick solve`.

usage: read_screen.py SCREENSHOT.png [OUT.json]
The screenshot must be the full phone screen (1179 or 1180 px wide, 2556 tall).
"""
import json
import sys

import cv2

import vision as V


def read(path):
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"cannot read {path}")
    return read_frame(img)


def read_frame(img):
    """Same as read() for an already-loaded BGR frame."""
    h, w = img.shape[:2]
    if abs(w - V.W) > 2 or abs(h - V.H) > 2:
        img = cv2.resize(img, (V.W, V.H), interpolation=cv2.INTER_AREA)
    blocks = V.read_blocks(img)
    bad = [k for k, b in blocks.items() if b["hp"] is None or b["dist"] > 0.09]
    if bad:
        raise SystemExit(f"unreadable blocks at {bad} (screenshot taken mid-animation?)")
    lx, count = V.read_launcher(img)
    if lx is None or count is None:
        raise SystemExit("launcher / ball count not found (take the screenshot while aiming)")
    return {
        "blocks": {f"{r},{c}": b["hp"] for (r, c), b in sorted(blocks.items())},
        "launch_x": round(float(lx), 1),
        "balls": int(count),
        "score": V.read_score(img),
    }


if __name__ == "__main__":
    pos = read(sys.argv[1])
    text = json.dumps(pos, indent=1)
    if len(sys.argv) > 2:
        open(sys.argv[2], "w").write(text)
    print(text)
