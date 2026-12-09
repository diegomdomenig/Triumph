"""Play Triumph's Klondike (draw 3) on a phone running WebDriverAgent.

    python tools/play.py              # start on a freshly dealt practice game

1. Click through the stock once to learn it. Only the top card of each draw shows its suit;
   the two under it show rank and colour, so their suits are deduced by elimination or guessed.
   A guess is corrected as soon as the card reaches the top of the waste.
2. Probe face-down tableau cards: when a column's face-up run can legally move somewhere, move
   it, read the card that turns over, and undo (the game allows undoing the last action).
3. Ask `solitaire best-move` for the line of play, play it, and repeat from the new screen.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "phone"))

from control import Control  # noqa: E402
from wda import Phone   # noqa: E402
import vision as V      # noqa: E402

SOLVER = os.path.join(HERE, "..", "target", "release", "solitaire")
STOCK_TAP = (1094, 506)
UNDO_TAP = (1025, 2270)
PLAY_REGION = (0, 380, 1178, 2200)       # cards only: the clock and score keep changing
FACE_STEP = 79                           # face-up cards are stacked this far apart
SUITS = {"red": "HD", "black": "CS"}
RANKS = V.RANKS


def name(c):
    return c["rank"] + c["suit"]


def rank_i(c):
    return RANKS.index(c["rank"])


class TakenOver(Exception):
    """The player took over from the control panel and has handed back."""


class Bot:
    def __init__(self, phone, time_ms=1000, probe=True, ctl=None):
        self.p, self.r = phone, V.Reader()
        self.ctl = ctl or Control(enabled=False)
        self.time_ms, self.probe_on = time_ms, probe
        self.talon = []          # stock + waste in draw order: {rank, colour, suit, sure}
        self.ptr = 0             # cards of the talon drawn so far (the waste)
        self.probed = {}         # column -> (face-down count when probed, top face-down card)
        self.s = None            # last screen read
        self.finished = False
        self.waited = False      # already gave the game a chance to finish by itself

    def check(self):
        """Between actions: pause here if the player wants to take over."""
        if self.ctl.checkpoint():
            raise TakenOver

    # ---- screen ----------------------------------------------------------------------------

    def look(self, still_s=0.3):
        img = self.p.wait_still(still_s=still_s, region=PLAY_REGION)
        self.img, self.s = img, self.r.read(img)
        return self.s

    def look_ok(self, tries=4):
        """Read until every column is readable."""
        for _ in range(tries):
            s = self.look()
            if all(c is not None for c in s["columns"]):
                return s
            time.sleep(0.3)
        raise RuntimeError("cannot read the tableau")

    def show(self):
        s = self.s
        cols = " ".join(f"{c[0]}:{','.join(V.name(x) for x in c[1])}" if c else "?" for c in s["columns"])
        print(f"  {cols} | waste {[V.name(c) for c in s['waste']]} | found {[V.name(c) for c in s['foundations']]}")

    # ---- talon model -----------------------------------------------------------------------

    def tap_stock(self):
        self.p.tap(*STOCK_TAP)
        self.ptr = 0 if self.ptr == len(self.talon) else min(self.ptr + 3, len(self.talon))

    def learn_stock(self):
        s = self.look_ok()
        if s["waste"]:                  # part of the stock is drawn: go round to an empty waste
            print("turning the waste back over first")
            while self.look(still_s=0.25)["waste"]:
                self.check()
                self.p.tap(*STOCK_TAP)
                time.sleep(0.2)
            s = self.look_ok()
        n = 52 - sum(c[0] + len(c[1]) for c in s["columns"]) - sum(rank_i(c) + 1 for c in s["foundations"] if c)
        print(f"learning the stock ({n} cards)")
        while len(self.talon) < n:
            k = min(3, n - len(self.talon))
            self.check()
            self.p.tap(*STOCK_TAP)
            for _ in range(5):
                w = self.look(still_s=0.25)["waste"]
                if len(w) >= k:
                    break
            else:
                raise RuntimeError(f"waste unreadable after draw: {[V.name(c) for c in w]}")
            for j, c in enumerate(w[-k:]):
                sure = j == k - 1
                self.talon.append(dict(rank=c["rank"], colour=c["colour"], suit=c["suit"] if sure else None, sure=sure))
            print("  drew", [V.name(c) for c in w[-k:]])
        self.ptr = len(self.talon)
        self.assign()

    def known_cards(self):
        """Cards whose identity is certain: face-up tableau, foundations, probed, sure talon."""
        out = set()
        for col in self.s["columns"]:
            out |= {V.name(c) for c in col[1]}
        for c in self.s["foundations"]:
            if c:
                out |= {r + c["suit"] for r in RANKS[:rank_i(c) + 1]}
        out |= {c for _, c in self.probed.values()}
        out |= {name(c) for c in self.talon if c["sure"]}
        return out

    def assign(self):
        """Give every unsure talon card a suit consistent with all the known cards."""
        known = self.known_cards()
        guessed = set()
        for c in self.talon:
            if c["sure"]:
                continue
            free = [s for s in SUITS[c["colour"]] if c["rank"] + s not in known]
            if len(free) == 1:
                c["sure"] = True                     # the other suit is accounted for
                known.add(c["rank"] + free[0])
            free = [s for s in free if c["rank"] + s not in guessed] or free or SUITS[c["colour"]]
            c["suit"] = free[0]
            guessed.add(name(c))

    def check_waste_top(self):
        """After a draw, compare the waste top with the model. Returns False if a guessed suit
        was wrong (the plan is then stale)."""
        w = self.s["waste"]
        fits = [p for p in range(len(w), len(self.talon) + 1)
                if all(t["rank"] == c["rank"] and t["colour"] == c["colour"]
                       for t, c in zip(self.talon[p - len(w):p], w))]
        if self.ptr not in fits:                    # a tap was lost (or doubled): find our place
            if not fits:
                raise RuntimeError(f"waste {[V.name(c) for c in w]} is nowhere in the talon")
            self.ptr = min(fits, key=lambda p: abs(p - self.ptr))
            print(f"  waste is at {self.ptr} of {len(self.talon)}, re-planning")
            return False
        if self.ptr == 0:
            return True
        top, want = w[-1], self.talon[self.ptr - 1]
        if want["sure"] and top["suit"] == want["suit"]:
            return True
        ok = top["suit"] == want["suit"]
        want["suit"], want["sure"] = top["suit"], True
        if not ok:
            print(f"  waste top is {name(want)}, not the guessed suit")
        self.assign()                       # an unsure twin of this card gets the other suit
        return ok

    # ---- position for the solver -----------------------------------------------------------

    def position(self):
        tab = []
        for i, (n_down, up) in enumerate(self.s["columns"]):
            hidden = n_down
            pr = self.probed.get(i)
            if pr and pr[0] == n_down and n_down > 0:
                hidden = ["??"] * (n_down - 1) + [pr[1]]
            tab.append({"hidden": hidden, "up": [V.name(c) for c in up]})
        return {
            "foundation": [V.name(c) for c in self.s["foundations"] if c],
            "tableau": tab,
            "waste": [name(c) for c in self.talon[:self.ptr]],
            "stock": [name(c) for c in self.talon[self.ptr:]],
            "time_ms": self.time_ms,
        }

    def solve(self):
        pos = self.position()
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(pos, f)
        res = subprocess.run([SOLVER, "best-move", f.name, "--time-ms", str(self.time_ms)],
                             capture_output=True, text=True)
        os.unlink(f.name)
        if res.returncode != 0:
            print(json.dumps(pos))
            raise RuntimeError("solver: " + res.stderr.strip())
        return json.loads(res.stdout)

    # ---- touches ---------------------------------------------------------------------------

    def col_x(self, i):
        return V.COL_X0 + i * V.COL_PITCH + V.CARD_W / 2

    def drag(self, a, b):
        self.p.gesture([(a[0], a[1], 0), (b[0], b[1], 150), (b[0], b[1], 60)])

    def card_point(self, i, k):
        """Grab point of face-up card k of column i: on its visible top strip."""
        return self.col_x(i), self.s["columns"][i][1][k]["y"] + 20

    def drop_point(self, i):
        up = self.s["columns"][i][1]
        return self.col_x(i), (up[-1]["y"] + 60 if up else V.TAB_Y0 + 100)

    def waste_point(self):
        top = self.s["waste"][-1]
        return top["x"] + 50, top["y"] + 60

    def found_slot(self, suit):
        for j, c in enumerate(self.s["foundations"]):
            if c and c["suit"] == suit:
                return j
        raise RuntimeError(f"no foundation for {suit}")

    @staticmethod
    def col_of(where):
        return int(where.split()[1]) - 1

    # ---- probing ---------------------------------------------------------------------------

    def probe_move(self, i):
        """A legal move of column i's whole face-up run: ('col', j) / ('found',) / None."""
        cols, found = self.s["columns"], self.s["foundations"]
        base = cols[i][1][0]
        if len(cols[i][1]) == 1:
            have = {c["suit"]: rank_i(c) for c in found if c}
            if rank_i(base) == have.get(base["suit"], -1) + 1:
                return ("found",)
        for j, (_, up) in enumerate(cols):
            if j == i:
                continue
            if up:
                last = up[-1]
                if last["colour"] != base["colour"] and rank_i(last) == rank_i(base) + 1:
                    return ("col", j)
            elif base["rank"] == "K" and cols[j][0] == 0:
                return ("col", j)
        return None

    def probe(self):
        for i, (n_down, up) in enumerate(self.s["columns"]):
            if n_down == 0 or not up or self.probed.get(i, (None,))[0] == n_down:
                continue
            mv = self.probe_move(i)
            if mv is None:
                continue
            self.check()                            # never between the move and its undo
            if mv[0] == "found":
                self.p.tap(*self.card_point(i, 0))
            else:
                self.drag(self.card_point(i, 0), self.drop_point(mv[1]))
            s = self.look()
            col = s["columns"][i]
            card = col[1][0] if col and col[0] == n_down - 1 and col[1] else None
            self.p.tap(*UNDO_TAP)
            self.look_ok()
            if self.s["columns"][i] is None or self.s["columns"][i][0] != n_down:
                raise RuntimeError(f"undo after probing column {i + 1} did not restore it")
            if card:
                self.probed[i] = (n_down, V.name(card))
                print(f"  probed column {i + 1}: {V.name(card)}")
        self.assign()

    # ---- playing a line --------------------------------------------------------------------

    def play_action(self, a):
        """Play one solver action. Returns False if the screen disagrees and we must re-plan."""
        if a["type"] == "draw":
            for _ in range(a["times"]):
                self.tap_stock()
            self.look()
            return self.check_waste_top()

        src, dst = a["from"], a["to"]
        if src == "waste":
            if not self.check_waste_top():          # its suit shows now; was the guess right?
                return False
            pt = self.waste_point()
            if dst == "foundation":
                self.p.tap(*pt)
            else:
                self.drag(pt, self.drop_point(self.col_of(dst)))
            self.talon.pop(self.ptr - 1)
            self.ptr -= 1
        elif src == "foundation":
            j = self.found_slot(a["card"][-1])
            self.drag((V.FOUND_X0[j] + 78, 470), self.drop_point(self.col_of(dst)))
        else:
            i = self.col_of(src)
            up = self.s["columns"][i][1]
            k = len(up) - len(a.get("cards", [a["card"]]))
            if dst == "foundation":
                self.p.tap(*self.card_point(i, k))
            else:
                self.drag(self.card_point(i, k), self.drop_point(self.col_of(dst)))

        s = self.look_ok()
        if dst == "foundation":
            ok = a["card"] in [V.name(c) for c in s["foundations"]]
        else:
            up = s["columns"][self.col_of(dst)][1]
            ok = bool(up) and V.name(up[-1]) == (a.get("cards") or [a["card"]])[-1]
        if not ok:
            print(f"  ! {a['text']} did not happen as expected")
        return ok

    def play(self):
        while True:
            try:
                return self._play()
            except TakenOver:
                # The stock order, suit guesses and probed cards may all be stale now.
                print("handed back: reading the game again and relearning the stock")
                self.talon, self.ptr, self.probed, self.waited = [], 0, {}, False

    def _play(self):
        self.learn_stock()
        t0 = time.time()
        while True:
            self.look_ok()
            self.show()
            if self.finishing():
                return "won"
            if self.probe_on:
                self.probe()
            try:
                res = self.solve()
            except RuntimeError as e:
                print("  !", e)
                time.sleep(0.5)
                continue
            if "mode" not in res:
                print("  ! solver:", res)
                continue
            print(f"[{time.time() - t0:5.1f}s] {res['mode']} p={res.get('win_probability')}: "
                  f"{len(res.get('line', []))} actions")
            if res["mode"] in ("won", "lost") or not res.get("line"):
                print("done:", res["mode"], res.get("notes"))
                return res["mode"]
            for a in res["line"]:
                self.check()
                print("  ", a["text"])
                if not self.play_action(a) or self.finishing():
                    break
            if self.finished:
                return "won"

    def finishing(self, wait_s=3.0):
        """The game plays the rest by itself once every card is face up in the tableau or on the
        foundations (none in the stock or waste). Give it `wait_s` to do so; True if it did."""
        if self.finished or self.talon or any(c[0] for c in self.s["columns"]):
            return self.finished
        t_end = time.time() + (0 if self.waited else wait_s)   # wait once, then only look
        self.waited = True
        while True:
            s = self.r.read(self.p.frame()[0])
            if all(c in ((0, []), None) for c in s["columns"]):     # empty table or score screen
                print("done: the game played the remaining cards itself")
                self.finished = True
                return True
            if time.time() >= t_end:
                return False
            time.sleep(0.2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--time-ms", type=int, default=1000, help="solver think time per call")
    ap.add_argument("--no-probe", action="store_true", help="don't probe face-down cards with move + undo")
    args = ap.parse_args()
    Bot(Phone(), time_ms=args.time_ms, probe=not args.no_probe, ctl=Control()).play()


if __name__ == "__main__":
    main()
