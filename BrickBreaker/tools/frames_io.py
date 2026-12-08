"""Load per-frame extraction with timestamps snapped to the 60 Hz frame grid.

Recorded frames are whole game frames, but container timestamps carry ~1 ms jitter
(= 2 px of ball travel). Frame numbers are assigned cumulatively: each frame advances by
round(dt / 16.67 ms), at least 1, and t becomes frame_number * 16.67 ms.
"""
import json

FRAME_MS = 1000.0 / 60.0


def load_frames(path):
    out, f, prev = [], 0, None
    for line in open(path):
        r = json.loads(line)
        r["t_raw"] = r["t"]
        if prev is not None:
            f += max(1, round((r["t"] - prev) / FRAME_MS))
        prev = r["t"]
        r["t"] = f * FRAME_MS
        out.append(r)
    return out
