"""Play Block Blast (Triumph's "Block Party") on a connected iPhone.

usage: play.py [--trays N] [--log DIR] [--probe] [bbot solve options, e.g. --bot lookahead --budget-ms 100]
Needs WebDriverAgent running (phone/start.sh), `bbot` built (cargo build --release) and the
game showing a tray. Geometry was measured on an iPhone 15 Pro (1179 x 2556 frames).
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "phone"))
from control import Control  # noqa: E402
from wda import Phone  # noqa: E402

BBOT = os.path.join(HERE, "..", "target", "release", "bbot")

BOARD_X0, BOARD_Y0, CELL = 65.7, 631.8, 130.3    # top-left corner of the 8x8 grid, cell pitch
TRAY_Y0, TRAY_Y1 = 1750, 2150                    # band holding the three tray pieces
TRAY_PITCH = 57.3                                # tray cells are drawn smaller than board cells
SLOT_EDGES = (393, 786)                          # x boundaries between the three tray slots


# A picked-up piece grows to board size and is drawn away from the finger: further than the
# finger has moved, and higher up. It snaps to the nearest cells on release. The exact rule
# depends on the piece and slot, so drawn_centre() is only a first guess (fitted on 27 drags,
# max error ~15 px in the middle of the board); place() measures the real position with a
# probe drag and corrects before placing.
def drawn_centre(gx, fx, fy, one_row):
    d = fx - gx
    x = gx + 6.72 + 0.9665 * d + 2.66e-4 * d * abs(d)
    y = -1145.35 + 1.93933 * fy - 2.44e-4 * fy * fy + (26.9 if one_row else 0.0)
    return x, y


def finger_guess(gx, tx, ty, one_row):
    """Invert drawn_centre by bisection (it is increasing in both coordinates)."""
    def solve(f, lo, hi, target):
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) < target else (lo, mid)
        return (lo + hi) / 2
    fx = solve(lambda v: drawn_centre(gx, v, 1500, one_row)[0], -500, 1700, tx)
    fy = solve(lambda v: drawn_centre(gx, 600, v, one_row)[1], 600, 2500, ty)
    return fx, fy


def read_board(img):
    """8 rows of '#'/'.', or None while something is drawn over the board.

    A block fills its cell with flat colour; the "STREAK" banner after a combo covers cells
    only partly and with white text, so such cells are treated as unreadable."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    rows = []
    for r in range(8):
        row = ""
        for c in range(8):
            x = int(BOARD_X0 + (c + 0.5) * CELL)
            y = int(BOARD_Y0 + (r + 0.5) * CELL)
            p = hsv[y - 40:y + 40, x - 40:x + 40]
            coloured = ((p[..., 1] > 70) & (p[..., 2] > 120)).mean()
            if coloured > 0.9 and p[..., 2].std() < 30:
                row += "#"
            elif coloured < 0.02:
                row += "."
            else:
                return None
        rows.append(row)
    return rows


def read_tray(img):
    """Return [(shape rows, (cx, cy)) or None] for the three slots."""
    hsv = cv2.cvtColor(img[TRAY_Y0:TRAY_Y1], cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 1] > 70) & (hsv[..., 2] > 120)).astype(np.uint8)     # purple pieces have S ~117
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    cells = [[], [], []]
    for k in range(1, n):
        x, y, w, h, a = st[k]
        if 44 <= w <= 64 and 44 <= h <= 64 and a > 0.6 * w * h:
            cx, cy = x + w / 2, y + h / 2 + TRAY_Y0
            cells[sum(cx > e for e in SLOT_EDGES)].append((cx, cy))
    out = []
    for cs in cells:
        if not cs:
            out.append(None)
            continue
        xs, ys = [c[0] for c in cs], [c[1] for c in cs]
        x0, y0 = min(xs), min(ys)
        idx = {(round((y - y0) / TRAY_PITCH), round((x - x0) / TRAY_PITCH)) for x, y in cs}
        h, w = max(i for i, _ in idx) + 1, max(j for _, j in idx) + 1
        shape = ["".join("#" if (i, j) in idx else "." for j in range(w)) for i in range(h)]
        out.append((shape, ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)))
    return out


def wait_tray(phone, timeout=60.0):
    """Wait for a settled tray with at least one piece; return (frame, board, tray)."""
    t_end = time.time() + timeout
    last = None
    while time.time() < t_end:
        img, _ = phone.frame()
        tray = read_tray(img)
        board = read_board(img)
        if any(tray) and board is not None:
            cur = (board, [t and t[0] for t in tray])
            if cur == last:
                return img, cur[0], tray
            last = cur
        else:
            last = None
        time.sleep(0.2)
    return None, None, None


def wait_next_tray(phone, expected, timeout=15.0):
    """After a whole tray was dropped: wait for the new tray and return (frame, board, tray).

    The board is read from the screen when it is readable and settled, otherwise (STREAK banner,
    clear animation) the solver's prediction is used. If a drop failed, the tray stays partly
    full and the real board is waited for."""
    t_end = time.time() + timeout
    last, partial_since = None, None
    while time.time() < t_end:
        img, _ = phone.frame()
        tray = read_tray(img)
        shapes = [t and t[0] for t in tray]
        if all(tray):
            if shapes == last:
                board = read_board(img)
                if board is None or _full_line(board):
                    board = expected
                elif board != expected:
                    print("  board differs from the prediction; using the screen")
                return img, board, tray
            last, partial_since = shapes, None
        elif any(tray):
            partial_since = partial_since or time.time()
            if time.time() - partial_since > 1.0:
                print("  a piece was not placed; reading the board")
                img, board = wait_board(phone)
                return img, board, read_tray(img)
        else:
            last = partial_since = None
        time.sleep(0.05)
    return None, None, None


def _full_line(board):
    return any(r == "########" for r in board) or any(all(r[c] == "#" for r in board) for c in range(8))


def wait_board(phone, timeout=5.0):
    """After a drop: wait until line clears have finished; return (frame, board).

    A full row or column on screen means its clear animation is still running."""
    time.sleep(0.15)
    t_end = time.time() + timeout
    last = None
    while True:
        img, _ = phone.frame()
        board = read_board(img)
        if board is not None and ((board == last and not _full_line(board)) or time.time() > t_end):
            return img, board
        if board is None and time.time() > t_end + 5:
            raise TimeoutError("board unreadable for 10 s")
        last = board
        time.sleep(0.12)


def solve(board, shapes, streak, since_clear, extra):
    text = "\n".join(board) + "\n\n" + "\n\n".join("\n".join(s) for s in shapes) + "\n"
    out = subprocess.run([BBOT, "solve", "--json", "--streak", str(streak), "--since-clear", str(since_clear)] + extra,
                         input=text, capture_output=True, text=True, cwd=os.path.join(HERE, ".."))
    if out.returncode != 0:
        print(f"  bbot solve failed: {out.stderr.strip()}\n{text}")
        return None
    return json.loads(out.stdout)


def clamp(x, y):
    return min(max(x, 5), 1173), min(max(y, 5), 2550)


CANCEL_Y = 2480     # releasing here returns the piece to the tray (at the grab point it would
                    # still be drawn over the bottom rows and snap into them)
# Fast mode drag timing (ms). Drag speed does not change where a piece lands.
MOVE_MS, HOLD_MS = 120, 40


def _piece_box(img, base):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = (hsv[..., 1] > 70) & (hsv[..., 2] > 170)
    m &= np.abs(img.astype(np.int16) - base.astype(np.int16)).max(axis=2) > 60
    m[TRAY_Y0:] = False
    ys, xs = np.nonzero(m)
    if len(xs) < 2000:
        return None
    return xs.min(), ys.min(), xs.max(), ys.max()


def watch(phone, steps, size, min_run):
    """Run a gesture and return the centre of the piece while it was held still (None if unseen)."""
    base, seq = phone.frame()
    th = threading.Thread(target=phone.gesture, args=(steps,))
    th.start()
    boxes = []
    while th.is_alive():
        img, seq = phone.frame(newer_than=seq)
        boxes.append(_piece_box(img, base))
    best, run, prev = None, 0, None
    for b in boxes:
        run = run + 1 if b is not None and b == prev else 1
        prev = b
        if b is not None and run >= min_run and abs(b[2] - b[0] - size[0]) < 30 and abs(b[3] - b[1] - size[1]) < 30:
            best = b
    return None if best is None else ((best[0] + best[2]) / 2, (best[1] + best[3]) / 2)


class Placer:
    """Drops pieces where the solver wants them.

    Aims with drawn_centre() plus a per-slot correction learnt from where pieces were actually
    drawn just before release. With probe=True every piece is first dragged to the guess and
    dropped back off the board, and the real drag is corrected by what that showed."""

    def __init__(self, phone, probe=False):
        self.phone, self.probe = phone, probe
        self.corr = {}                                  # (slot, one_row) -> mean (dx, dy) error

    def finger(self, slot, grab, shape, row, col):
        """Where to release `shape` (picked up at its tray centre `grab`) so its top-left cell
        lands on (row, col). Also returns the target centre."""
        h, w = len(shape), len(shape[0])
        tx = BOARD_X0 + (col + w / 2) * CELL
        ty = BOARD_Y0 + (row + h / 2) * CELL
        cx, cy = self.corr.get((slot, h == 1), (0.0, 0.0))
        return clamp(*finger_guess(grab[0], tx - cx, ty - cy, h == 1)), (tx, ty)

    def place_tray(self, steps, tray, ctl=None):
        """Drop every piece of a solved tray, back to back without looking at the screen.
        Returns False if the player took over before all pieces were dropped.

        One request per piece: several touches in one W3C action sequence put the pieces in the
        wrong place (XCTest does not handle lifting and moving the finger within a sequence)."""
        for k, st in enumerate(steps):
            if k and ctl and ctl.checkpoint():
                return False
            shape, grab = tray[st["slot"]]
            (fx, fy), _ = self.finger(st["slot"], grab, shape, st["row"], st["col"])
            self.phone.gesture([(grab[0], grab[1], 0), (fx, fy, MOVE_MS), (fx, fy, HOLD_MS)])
        return True

    def place(self, slot, grab, shape, row, col):
        """Drop `shape` (picked up at its tray centre `grab`) with its top-left cell at (row, col).
        Returns where it was drawn relative to the target, if seen."""
        h, w = len(shape), len(shape[0])
        key = (slot, h == 1)
        cx, cy = self.corr.get(key, (0.0, 0.0))
        (fx, fy), (tx, ty) = self.finger(slot, grab, shape, row, col)
        size = (w * CELL - 8, h * CELL - 8)
        if self.probe:
            seen = watch(self.phone, [(grab[0], grab[1], 0), (fx, fy, 150), (fx, fy, 300),
                                      (grab[0], CANCEL_Y, 150), (grab[0], CANCEL_Y, 50)], size, 5)
            if seen is not None:
                # local gains of drawn_centre are ~1.1 (x) and ~1.2 (y)
                fx, fy = clamp(fx + (tx - seen[0]) / 1.1, fy + (ty - seen[1]) / 1.2)
        seen = watch(self.phone, [(grab[0], grab[1], 0), (fx, fy, 200), (fx, fy, 150)], size, 3)
        if seen is None:
            return None
        err = (seen[0] - tx, seen[1] - ty)
        if not self.probe:
            # error of the uncorrected guess = this error + the correction already applied
            old = self.corr.get(key)
            raw = (err[0] + cx, err[1] + cy)
            self.corr[key] = raw if old is None else (0.7 * old[0] + 0.3 * raw[0], 0.7 * old[1] + 0.3 * raw[1])
        return round(err[0]), round(err[1])


def play_fast(phone, placer, args, extra, ctl):
    """Solve each tray once and drop all of its pieces without checking the board in between."""
    streak = since_clear = 0
    img, board, tray = wait_tray(phone)
    for n in range(1, args.trays + 1):
        if img is None:
            print("no tray for 15 s; game over?")
            return
        if ctl.checkpoint():
            # The player has been playing: read everything again. The streak count is unknown
            # now; starting from 0 only makes the solver value combos a little less.
            streak = since_clear = 0
            img, board, tray = wait_tray(phone)
            continue
        t0 = time.time()
        slots = [i for i in range(3) if tray[i]]
        sol = solve(board, [tray[i][0] for i in slots], streak, since_clear, extra)
        if sol is None:
            img, board, tray = wait_tray(phone)
            continue
        if not sol["steps"]:
            print("no legal placement; game over")
            return
        steps = [dict(st, slot=slots[st["tray_slot"]]) for st in sol["steps"]]
        t1 = time.time()
        if not placer.place_tray(steps, tray, ctl):
            streak = since_clear = 0
            img, board, tray = wait_tray(phone)
            continue
        t2 = time.time()
        for st in steps:
            # same rule as Scoring::score (combo_reset_after = 3)
            if st["rows_cleared"] or st["cols_cleared"]:
                streak, since_clear = st["combo_streak"], 0
            elif streak > 0:
                since_clear += 1
                if since_clear >= 3:
                    streak = since_clear = 0
        if args.log:
            cv2.imwrite(os.path.join(args.log, f"tray{n:03}.png"), img)
            json.dump(sol, open(os.path.join(args.log, f"tray{n:03}.json"), "w"))
        img, board, tray = wait_next_tray(phone, steps[-1]["board_after"])
        print(f"tray {n:3}  solve {1000 * (t1 - t0):4.0f}  drops {1000 * (t2 - t1):5.0f}  "
              f"next tray {1000 * (time.time() - t2):5.0f} ms  streak {streak}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trays", type=int, default=10 ** 9)
    ap.add_argument("--log", help="save the frame and solve output of every tray here")
    ap.add_argument("--careful", action="store_true",
                    help="place one piece per request and check the board after each (slower)")
    ap.add_argument("--probe", action="store_true", help="with --careful: test-drag every piece first")
    args, extra = ap.parse_known_args()
    if args.log:
        os.makedirs(args.log, exist_ok=True)

    phone, ctl = Phone(), Control()
    placer = Placer(phone, probe=args.probe)
    if not args.careful:
        play_fast(phone, placer, args, extra, ctl)
        return
    streak = since_clear = 0
    drops = open(os.path.join(args.log, "drops.jsonl"), "a", buffering=1) if args.log else None
    for n in range(1, args.trays + 1):
        if ctl.checkpoint():
            streak = since_clear = 0
        img, board, tray = wait_tray(phone)
        if img is None:
            print("no tray for 60 s; game over?")
            return
        if args.log:
            cv2.imwrite(os.path.join(args.log, f"tray{n:03}.png"), img)
        t0 = time.time()
        slots = [i for i in range(3) if tray[i]]
        failures = 0
        # Place one piece at a time and re-solve from the board actually on screen, so a
        # misplaced piece never leaves the rest of the tray following a stale plan.
        while slots:
            sol = solve(board, [tray[i][0] for i in slots], streak, since_clear, extra)
            if sol is None:
                break                       # misread position: read the screen again
            if not sol["steps"]:
                print("no legal placement; game over")
                return
            st = sol["steps"][0]
            slot = slots[st["tray_slot"]]
            shape, grab = tray[slot]
            err = placer.place(slot, grab, shape, st["row"], st["col"])
            if drops:
                drops.write(json.dumps(dict(shape=shape, slot=slot, grab=grab, row=st["row"], col=st["col"],
                                            error=err)) + "\n")
            img, board_now = wait_board(phone)
            # judge by the board, not the tray: after the last piece the tray refills at once
            if board_now == board:
                failures += 1
                print(f"  slot {slot} {shape} at ({st['row']},{st['col']}) was not placed (drawn {err} px off)")
                if failures >= 3:
                    print("giving up on this tray")
                    return
                continue
            if board_now != st["board_after"]:
                print(f"  slot {slot} {shape} landed somewhere else than ({st['row']},{st['col']}); re-solving")
                if args.log:
                    tag = f"miss{n:03}_{slot}"
                    cv2.imwrite(os.path.join(args.log, tag + ".png"), img)
                    json.dump(dict(before=board, expected=st["board_after"], actual=board_now, step=st,
                                   error=err), open(os.path.join(args.log, tag + ".json"), "w"))
            # same rule as Scoring::score (combo_reset_after = 3)
            if st["rows_cleared"] or st["cols_cleared"]:
                streak, since_clear = st["combo_streak"], 0
            elif streak > 0:
                since_clear += 1
                if since_clear >= 3:
                    streak = since_clear = 0
            board = board_now
            slots.remove(slot)
        print(f"tray {n:3}  total {1000 * (time.time() - t0):5.0f} ms  streak {streak}", flush=True)


if __name__ == "__main__":
    main()
