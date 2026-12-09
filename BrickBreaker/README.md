# brick: a BrickBreaker (Triumph) bot

Given a position (blocks with their hp, where the launcher sits, how many balls), `brick solve`
returns the launch angle that maximises expected score. It has two parts:

* a physics engine calibrated frame by frame against screen recordings of the real game;
* a solver that simulates every angle and scores each result by the damage it deals plus how
  dangerous the board it leaves is. It then re-checks the best angles with noisy physics.

```
crates/brick       library: geometry, physics (event-driven), spawn model, evaluation, solver, self-play
crates/brick-cli   the `brick` binary: solve / replay / selfplay / bench
tools/             Python + OpenCV: screen reader, recording extraction, calibration scripts
data/              per-frame extractions and volley tables of the three recordings
examples/          sample position JSON
```

## Quick start

```sh
cargo build --release
B=target/release/brick            # brick.exe on Windows

$B solve examples/recB_turn20.json            # depth 1: about 5 ms
$B solve examples/recB_turn20.json --depth 2  # also samples the next row; about 20-40 ms
$B solve examples/recB_turn20.json --json     # angle, direction, aim point, candidates
$B replay data/rec1_volleys.json data/recA_volleys.json data/recB_volleys.json
$B selfplay --games 32 --max-turns 100 --hp-scale 3     # benchmark under a harder spawn
cargo test --release
```

Screenshot to position (Python env in `.venv`: `pip install opencv-python numpy`):

```sh
cd tools && ../.venv/Scripts/python read_screen.py shot.png ../pos.json && cd .. && $B solve pos.json
```

Playing on a connected iPhone (WebDriverAgent, see [../phone/](../phone/)): start `../phone/start.sh`,
open a game so it waits for the first shot, then

```sh
cd tools && ../.venv/bin/python play.py            # --turns N, --depth 2, --log DIR
```

Aiming: press on the launcher ball and pull back. The game takes the shot direction from the
finger towards a fixed point (589, 1869.7), not from the ball, with vertical finger movement
scaled by 0.848. Shots flatter than about 14.5° are refused (no aim line), so the default
`min_angle_deg` is 15. Moving back onto the ball before releasing cancels the shot.

### Position format

```json
{"blocks": {"1,0": 36, "2,4": 7, "4,0": 22}, "launch_x": 1149.1, "balls": 20}
```

`"r,c"` is grid row and column. Rows 1..7 run top to bottom as shown while aiming: the newest
row is row 1, and a block still in row 7 after the volley ends the game. Columns run 0..6, left
to right. `launch_x` is the launcher ball's x in screen pixels (1179 px wide screen). `turn` is
optional; it defaults to `balls`.

### Output

The angle is the elevation in degrees, from 0 (right) through 90 (straight up) to 180 (left).
`--json` also gives the unit direction `(dx, dy)` with y pointing down, the launch point, and
an `aim_point` 600 px along the shot, for the drag automation.

## What the recordings showed

Three recordings were used: 17 s, 84 s (a full game from turn 1 to game over) and 140 s, giving
32 volleys with known before/after boards. They were analysed with `tools/extract.py`,
`volleys.py`, `bounces.py` and `fit_geometry.py`.

| | |
|---|---|
| Score | 1 point per hit, so score = total hp removed. The on-screen counter lags: the last hit of a volley sometimes shows up in the next one. |
| Turns | Turn n fires n balls (+1 ball per turn, no pickups). |
| Spawn | One new row per turn, every block with the same hp, which depends only on the turn: `1 2 3 5 6 8 10 12 13 15 17 19 21 23 25 27 29 32 34 36 38` (turns 1-21, identical across games). Beyond that +2/turn is assumed. A row has 1-5 blocks (6/17/37/23/17 %) in uniform columns. |
| Game over | A block still in row 7 after a volley is pushed into the launcher row. |
| Field | 1179 px wide (native iPhone width), 7 x 9 grid with a 168.43 px pitch. Blocks are 160 px squares; row 0 tops at y = 479.5. Ceiling at y = 480.5. |
| Ball | Behaves like radius 24.5 (drawn 24). Moves at 35.12 px/frame (2.107 px/ms, constant) and launches 6 frames apart from y = 1962.3. |
| Physics | Physics runs at 120 Hz: launches fall on half-frame boundaries. Bounces off walls and faces are mirror reflections; corners behave as round (the ball is a true circle). Contacts carry about ±1.5 px of noise from the engine's discrete solver. |
| Landing | The next launch x is where the first ball comes down (centre reaches y ≈ 1966); median error is 4 px. |

### Engine accuracy

When the 32 recorded volleys are replayed from their starting boards, **18 reproduce the exact
final board**. Damage is exact or within ±2 in most of the others. The rest go wrong after a
corner bounce: the real engine's corner normals differ from an exact continuous model by a few
degrees, and long multi-bounce paths are chaotic. The solver therefore treats corner bounces as
noisy (3° std-dev) and prefers angles that do well across that noise and ±0.05° of aim error.

## Solver

1. Sweep every angle in 0.1° steps (about 1,600 volleys, event-driven physics, about 20 µs per
   20-ball volley).
2. Value each angle as `damage + w · features(board left behind) · turn_value`. The features
   are hp and block count per row, weighted toward the rows about to become fatal, plus open
   lanes, launcher position and total hp. A lost game costs 25 turns of points.
3. Smooth the values over ±0.2° and keep the 10 best distinct angles. Re-simulate each 24 times
   with random corner noise and angle error, and pick the best mean.
4. `--depth 2`: for the best 4, sample the next row and add the best follow-up volley's value.

### Self-play results

Self-play uses the spawn model and noisy physics, with the same seeds for every policy. At
normal difficulty, every policy survives to the 100-turn cap. Score is then just the hp
spawned (about 32k), so nothing can be compared. With spawned hp multiplied (stress test):

| policy | hp x2 mean score | hp x2 turns | hp x3 mean score | hp x3 turns |
|---|---|---|---|---|
| greedy damage (`weights/greedy.json`) | 42,925 ± 3,690 | 79.7 | 11,621 ± 1,539 | 35.3 |
| heuristic, depth 1 (default) | 58,188 ± 2,560 | 94.8 | 14,127 ± 2,073 | 38.8 |
| heuristic, depth 2 | 56,448 ± 2,832 | 93.2 | 18,334 ± 2,651 | 42.8 |

32 games each, max 100 turns. The weights are hand-set and not yet tuned.

## Open questions and next steps

* **Spawn hp after turn 21** is extrapolated, and the step from turn 17 to 18 was +3. A
  recording of a long game would settle the ramp, which decides how long survival is possible.
* **Tuning.** Tune the weights by CMA-ES on stress-test self-play (as in BlockBlast). Then
  consider rollouts or a learned value function, and a deeper search when the board is
  dangerous.
* **Physics.** Corner normals and landing are the remaining error sources. More recordings,
  especially at higher frame rates, would allow a closer match to the engine's 120 Hz solver.
