# Triumph

Bots that play mobile puzzle games as well as possible. Each folder is a separate Rust project with its own README.

| folder | game | what the bot does |
|---|---|---|
| [BlockBlast](BlockBlast/) | Block Blast (8x8 block placement) | Searches every order and position for the 3-piece tray, scores boards with CMA-ES-tuned weights, and looks ahead at the next tray with Monte Carlo sampling |
| [BrickBreaker](BrickBreaker/) | Brick Breaker | Picks the launch angle with the best expected score, using a physics engine calibrated against recordings of the real game |
| [Solitaire](Solitaire/) | Klondike (draw 3) | Finds the line of play most likely to win, including positions with face-down cards |

To build a project, open its folder and run `cargo build --release`.

## Playing on a connected iPhone

The bots can play the real games (practice mode) on an iPhone connected over USB, through
WebDriverAgent. `phone/` holds the shared phone client; each game's `tools/play.py` is its bot.
Setup once:

```
python3 -m venv .venv && .venv/bin/pip install -r phone/requirements.txt
(cd BrickBreaker && cargo build --release)   # likewise BlockBlast and Solitaire
```

### Control panel

```
python3 panel/server.py        # opens http://localhost:8765
```

1. Start WebDriverAgent from the panel (or run `phone/start.sh` yourself). The free signing
   profile expires after 7 days; if WebDriverAgent doesn't come up, check `phone/wda.log`.
2. Pick the game, open it on the phone, and press **Start**.
3. **Take over** (or press <kbd>T</kbd>) pauses the bot once its current action is done: a shot,
   a piece or a card move. Play as long as you like, then **Hand back**: the bot reads the game
   from the screen and carries on.
   * BrickBreaker: waits for the aim screen and shoots from there.
   * Block Blast: reads the board and tray again; the streak count it tracks restarts at 0.
   * Solitaire: the stock order, suit deductions and probed cards may be stale, so the bot goes
     round the stock once to relearn it (a recycle) and probes again.
4. **Stop** ends the bot. The panel also shows the bot's log and a live view of the phone.

The panel only uses Python's standard library. Each bot runs as its own process; the panel sends
it `pause`, `resume` and `stop` on stdin (see `phone/control.py`). Run from a terminal, the
bots behave as before.
