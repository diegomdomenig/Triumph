"""Per-frame extraction: extract.py VIDEO OUT.jsonl

One JSON line per frame: i, t (ms), balls [[x,y]...], launcher [x, count], score,
blocks {"r,c": hp} (hp -1 when the number could not be read), bad (max glyph distance).
"""
import json
import sys

import cv2

import vision as V


def main():
    src, out = sys.argv[1], sys.argv[2]
    cap = cv2.VideoCapture(src)
    with open(out, "w") as fh:
        i = 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC)
            blocks = V.read_blocks(f)
            bad = max([b["dist"] for b in blocks.values()] + [0.0])
            lx, cnt = V.read_launcher(f)
            rec = {
                "i": i, "t": round(t, 2),
                "balls": [[round(x, 1), round(y, 1)] for x, y in V.read_balls(f)],
                "launcher": [None if lx is None else round(lx, 1), cnt],
                "score": V.read_score(f),
                "blocks": {f"{r},{c}": (-1 if b["hp"] is None else b["hp"]) for (r, c), b in blocks.items()},
                "bad": round(bad, 3),
            }
            fh.write(json.dumps(rec) + "\n")
            i += 1
    print(src, i, "frames")


if __name__ == "__main__":
    main()
