# bbot: a Block Blast bot in Rust

A fast engine and a bot for the 8x8 block-placement puzzle *Block Blast*. Pieces are
fixed polyominoes (no rotation). You get a tray of 3, place all of them in any order,
and full rows and columns clear after every placement.

```
crates/bbot        library: engine, generators, evaluation, search, lookahead, tuning, simulator
crates/bbot-cli    the `bbot` binary: simulate / solve / play / tune
pieces.toml        piece set (edit to match the real game)
scoring.toml       scoring constants
weights/tuned.toml evaluation weights produced by `bbot tune` (loaded automatically)
weights/tuned_survival.toml  the same, tuned for median survival instead of mean score
```

## Quick start

```sh
cargo build --release
B=target/release/bbot            # bbot.exe on Windows

$B simulate --games 1000 --seed 1 --generator uniform --bot search
$B simulate --games 1000 --generator adaptive --bot lookahead          # Stage 4, 100 ms/move
$B simulate --games 1000 --bot lookahead --mode exact                  # Stage 4, ~10 ms/move
$B solve example_puzzle.txt              # or: cat puzzle.txt | $B solve
$B solve example_puzzle.txt --json       # machine-readable placements
$B play --seed 7 --delay-ms 200          # watch a game
$B tune --games 300 --generations 30     # Stage 3 (CMA-ES), writes weights/tuned.toml
cargo test --release                     # unit + property tests
cargo bench -p bbot                      # criterion benchmarks
```

Common options: `--pieces FILE`, `--scoring FILE`, `--weights auto|hand|basic|FILE`
(`auto` = `weights/tuned.toml` if it exists, else the hand-set weights), and
`--bot greedy|search|lookahead`. Lookahead options: `--mode mc|exact|hybrid`, `--top-k`,
`--samples N` (fixed and deterministic) or `--budget-ms` (time-limited, default 100),
`--depth 1|2`, `--loss-factor`, and
`--bot-model` (the generator the bot *assumes*; default `weighted`, i.e. the piece-file
weights). `--generator adaptive:<strength>` sets the adversary's strength
(default 2; a negative value gives a *friendly* generator).

## Results

All numbers come from 1,000 games, seed 12345, using the default scoring and piece set. Every
bot plays **the same trays** for a given seed, because the tray sequence depends only on
the seed and the generator. Comparisons between bots are therefore paired, and `z` is the paired
mean difference divided by its standard error. `weighted` gives exactly the same trays as
`uniform` with the default piece weights, so it is not listed separately. Machine:
28-thread x86-64 desktop, Windows 11, built with `--release` (x86-64-v3).

### Score by stage (uniform generator)

| stage | bot | mean ± s.e. | median | p10 | p90 | mean trays | think / tray | games/s |
|---|---|---|---|---|---|---|---|---|
| — | greedy, basic eval | 437 ± 12 | 352 | 110 | 863 | 9.8 | 2 µs | — |
| 1 | tray search, basic eval (points + empty cells) | 4,894 ± 212 | 2,480 | 561 | 11,672 | 21.8 | 0.55 ms | — |
| 2 | tray search, 15-feature eval, hand weights | 172,764 ± 8,220 | 79,534 | 5,023 | 459,380 | 134.0 | 1.3 ms | — |
| 3 | tray search, CMA-ES weights (`tuned.toml`) | 233,887 ± 10,250 | 108,196 | 7,762 | 653,912 | 163.6 | 1.2 ms | 134 |
| 4 | lookahead `--mode exact` | 319,930 ± 14,946 | 139,668 | 10,442 | 854,136 | 202.1 | 10 ms | 12.6 |
| 4 | **lookahead `--mode mc`, 100 ms** (spec) | **523,613 ± 25,898** | **233,730** | 16,591 | 1,380,804 | 221.4 | 107 ms | 1.1 |
| 4 | lookahead `--mode hybrid`, 100 ms | 534,923 ± 24,304 | 222,451 | 20,021 | 1,584,358 | 228.5 | 107 ms | 1.1 |

The greedy bot is the same evaluation applied one piece at a time, without searching the tray. With
hand weights it gets 1,923 and with tuned weights 2,640. The tray search, not the
evaluation alone, accounts for most of the gap between greedy and Stage 1.

### Adaptive (adversarial) generator

| bot | mean ± s.e. | median | p10 | p90 | mean trays |
|---|---|---|---|---|---|
| greedy, basic eval | 398 | — | — | — | 8.7 |
| tray search, basic eval | 3,051 | — | — | — | 16.6 |
| tray search, hand weights | 42,616 | — | — | — | 56.8 |
| tray search, tuned weights | 60,580 ± 3,035 | 24,708 | 2,982 | 157,476 | 67.4 |
| lookahead exact | 76,208 ± 3,524 | 34,463 | 3,492 | 197,800 | 78.8 |
| **lookahead mc, 100 ms** | **128,442 ± 5,504** | **60,184** | 6,823 | 353,902 | **94.1** |
| lookahead hybrid, 100 ms | 126,353 ± 6,971 | 54,918 | 5,632 | 307,620 | 88.8 |

The weights were tuned on `uniform` only, and every improvement carries over to the adversary.

### Stage 3: tuning

* **Mean-score objective** (`weights/tuned.toml`): 30 generations × 12 candidates × 300
  games (about 108k games), starting from the hand weights. On 1,000 unseen validation games the final
  CMA-ES mean scored 257,830 against 157,226 for the start weights (+64%) and was chosen. On the
  benchmark seeds above it scores +35% over the hand weights.
* **Median-survival objective** (`weights/tuned_survival.toml`): 30 generations × 12 ×
  300 games. The validation median rose from 287 to 1,145 placements. These weights do
  what they were tuned for, but **lose on score**:

  | generator | weights | mean score | mean trays |
  |---|---|---|---|
  | uniform | score-tuned | **233,887** | 163.6 |
  | uniform | survival-tuned | 68,469 | **542.0** |
  | adaptive | score-tuned | **60,580** | 67.4 |
  | adaptive | survival-tuned | 28,219 | **195.3** |

  Every difference here has `|z| > 10`. The survival weights play safe and seldom set up big
  multi-line combos, so their games last 3.3× longer and score 3.4× less. The default
  stays the score-tuned set.

### Stage 4: does lookahead beat Stages 1–3?

**Yes.** These are paired differences against Stage 3 (tray search with tuned weights) on the same 1,000 seeds:

| generator | mode | score diff | z | trays diff | z | lookahead better in |
|---|---|---|---|---|---|---|
| uniform | mc 100 ms | +289,726 (+124%) | 10.8 | +57.7 | 7.6 | 652 / 1000 |
| uniform | hybrid 100 ms | +301,036 (+129%) | 11.9 | +64.9 | 8.0 | 659 / 1000 |
| uniform | exact | +86,043 (+37%) | 5.0 | +38.5 | 5.4 | 528 / 1000 |
| adaptive | mc 100 ms | +67,862 (+112%) | 10.8 | +26.7 | 9.1 | 674 / 1000 |
| adaptive | hybrid 100 ms | +65,773 (+109%) | 8.8 | +21.4 | 7.4 | 641 / 1000 |
| adaptive | exact | +15,628 (+26%) | 3.7 | +11.4 | 4.8 | 495 / 1000 |

Findings, including the negative ones:
* **Monte Carlo with the full 100 ms budget roughly doubles the score.** `hybrid` and
  `mc` are statistically tied, so `mc` stays the default mode.
* **A small sample count is not enough.** A 200-game pilot with a fixed 8 samples per
  candidate gained score (+58%, z = 2.9) but **no survival** (+0.8 trays). The survival gain
  only appears with the hundreds of samples the 100 ms budget allows.
* **Depth 2 is worse than depth 1** at equal cost. In a 200-game pilot, depth 2 with 4 samples
  scored 211,674 against 349,466 for depth 1 with 8 samples (z = −3.05, −33 trays). Its samples are
  spread too thin, so its estimates are noisier than depth 1's. It is still available as `--depth 2`.
* **`exact` is the low-latency option.** At about 10 ms per tray it captures roughly a third of
  the Monte Carlo gain on uniform with no sampling noise, and it is fully deterministic.

### Benchmarks (`cargo bench -p bbot`, idle machine)

Tray search with the full evaluation. The boards are in `benches/search.rs`; mixed = T4 + I3v + O2,
big = O3 + I5h + V5, small = dot + I2h + V3.

| board | mixed | big | small |
|---|---|---|---|
| empty | 5.24 ms | 1.20 ms | 13.6 ms |
| half full (clustered) | 185 µs | 8.3 µs | 873 µs |
| fragmented | 2.5 µs | 126 ns | 209 µs |
| nearly full | 110 ns | 110 ns | 85 µs |

* In real games the average is **1.2 ms per tray** (Stage 3, uniform), within the ~5 ms target.
  The empty board with three small pieces is the worst case, at 13.6 ms. It occurs only at the start of a game or
  right after a full-board clear, and it is dominated by the number of distinct final boards (about 40k).
* Evaluation of one board: 66–80 ns. Parts: fit potential 51 ns, regions 18 ns,
  near-complete lines 6 ns, isolated cells 5 ns.
* With the basic (2-feature) evaluation the search is 3–5× faster: 3.5 ms on an empty board with small pieces.
* Exact dead-tray probability (all 9,139 trays): 0.13–0.55 ms per board.

### Tests

52 tests, all passing (`cargo test --release`), and `cargo clippy --all-targets` is clean:
* unit tests per module;
* rule tests (simultaneous row and column clears, order-dependent trays, game over, combo sequence);
* property tests comparing line clears, legal positions and whole random games (boards, points,
  combo state, under random scoring configurations) against a naive 2D-grid reference
  implementation (`reference.rs`);
* exact feasibility checked against the full search on 3,000 random cases;
* simulator reproducibility.

## Design

### Board and pieces
* `Board(u64)`, bit `row*8 + col`, row 0 on top.
* Every piece stores its shape anchored at the top-left of its bounding box, its cell
  offsets, the list of all legal-position masks on an empty board (`placements`), and
  an `anchor_mask` of anchors where the bounding box fits.
* **Legality**: `mask & board == 0`.
* **All legal positions at once** (`Piece::fit_map`): `anchor_mask & AND_cells(!board >> offset)`.
  Bit `a` of `!board >> off` says whether cell `a+off` is empty, so one shift-AND per
  cell gives the bitmap of every legal anchor. The anchor mask keeps shifted bits from
  wrapping across rows. Move generation iterates the set bits. The precomputed
  placement list is the reference that tests check this against.
* **Line clears** (`board::clear_lines`): `x = b & b>>1; x &= x>>2; x &= x>>4` leaves a
  bit in column 0 of each full row (the same with 8/16/32 for columns). Multiplying by
  `0xFF` or `0x0101..01` spreads those bits back over the whole lines. That's 12 ALU ops, no
  loop, and rows and columns clear simultaneously (a shared cell is cleared once). The
  8 row/column mask tables also exist, and the tests check the fast version against them.

### Rules and scoring (`scoring.toml`)
`points = cells * points_per_cell + points_per_line * L * L * multiplier` for `L` lines
cleared at once (`L * 1` instead of `L * L` if `multi_line_bonus = false`).
`multiplier = 1 + combo_step * (streak - 1)`, where `streak` counts clearing placements.
A streak survives up to `combo_reset_after - 1` consecutive non-clearing placements and
resets on the `combo_reset_after`-th (default 3). The streak carries across trays. A new
tray is dealt only when all 3 pieces are placed. The game ends when none of the
remaining pieces fits. Trays are **not** guaranteed to be placeable.

### Generators (`generator.rs`)
Generators are stateless distributions `sample_tray(board, &mut Rng)`. The game loop
owns a per-game RNG derived from `(seed, game index)` with SplitMix64, and all RNGs are an
in-crate xoshiro256**, so results are bit-for-bit reproducible and do not depend on
crate versions.
* `uniform`: each slot independently uniform over the set.
* `weighted`: each slot independently by the `weight` in `pieces.toml`. With the
  default (all weights 1) it produces exactly the same trays as `uniform`.
* `adaptive`: board-aware and adversarial. For each piece,
  `badness = 1 - fits(board) / fits(empty board)`, and its weight is
  `weight * exp(strength * badness)`. Pieces that fit poorly become up to `e^strength` times
  more likely. `strength < 0` makes it friendly instead.

### Stage 1: exhaustive tray search (`search.rs`)
Breadth-first over "pieces placed": layer `d` holds every distinct state after `d`
placements, keyed by `(board, remaining pieces, combo state)`.
* Every order and every position of the 3 pieces is enumerated, and lines are cleared after each
  placement, so orders that only work because of an intermediate clear are found.
* **Duplicate pieces** are always placed lowest-tray-slot-first, so identical
  orders are never generated.
* **Transposition table**: states reached by different paths are merged, keeping the
  path with more points. That's exact, because the future is identical and the evaluation increases
  with points (the points weight is clamped to be >= 0 for this reason).
* Final boards are evaluated once each. The board-feature part of the evaluation is cached
  per board, and the points/combo part is added per path.
* Returns the best line and, for lookahead, the top K lines with distinct final
  `(board, combo)` states.
* **Fallback**: if no order places all pieces, the bot plays the dead-end line with the
  **most points**, then the most pieces placed (the game ends either way, so points are
  what matter). This is the design choice for the spec's "place as many as possible /
  maximise points".

### Stage 2: evaluation (`eval.rs`)
A weighted sum of 15 features (weights in `EvalWeights`, saved as TOML):

| feature | meaning |
|---|---|
| `points` | points scored this turn |
| `empty_cells` | number of empty cells |
| `fit_any` | P(a random piece, weighted by generation probability, fits somewhere) |
| `fit_critical` | the same, over the *critical* pieces only (>= 5 cells: 3x3, 1x5, 5x1, 5-cell corners, 2x3, 3x2; override per piece with `critical = true/false`) |
| `fit_positions` | `sum(prob * ln(1 + number of legal positions))` |
| `tray_dead` | `1 - fit_any^3`: chance that the next tray holds a piece that does not fit now |
| `regions` | connected empty regions (bit-parallel flood fill) |
| `isolated1`, `isolated2` | empty regions of size 1 and 2 (bit-parallel neighbour counting) |
| `roughness` | filled/empty transitions between adjacent cells, rows and columns |
| `near_lines1`, `near_lines2` | rows + columns with exactly 1 / 2 empty cells (SWAR byte popcount, plus an 8x8 transpose for columns) |
| `combo_active`, `combo_streak`, `combo_since_clear` | combo state: alive?, `ln(1+streak)`, misses since the last clear |

Fit potential is the expensive feature. Each distinct row pattern in the piece set (8 in
the default set) is turned into a fit map once per board, and a piece's map is the AND
of its rows' maps shifted by the row offset. Pieces are grouped by height so the row
loop is unrolled by const generics. A full evaluation takes about 70 ns.

### Stage 3: tuning (`cmaes.rs`, `tune.rs`)
CMA-ES is implemented in-crate: full covariance, rank-one plus rank-mu updates, Jacobi
eigendecomposition. It's about 200 lines, with no heavy linear-algebra dependency, and is
tested on an ill-conditioned quadratic. It searches in `weight / typical magnitude` space. All candidates of a
generation play the **same** fixed-seed games (common random numbers), and every
(candidate, game) pair runs in parallel with rayon. Objectives are `mean-score` and
`median-survival` (median placements). The best-of-generation fitness is biased upward by
noise, so the final weights are picked **on unseen validation seeds** among: the start
weights, the final CMA-ES mean, and the 3 best candidates seen during training.

### Stage 4: lookahead (`lookahead.rs`)
1. Run the tray search and keep the top K distinct final states (default K = 6).
2. Repeatedly sample a next tray from the bot's *model* generator and solve it with the
   Stage 1 search from every candidate's final state. All candidates see **the same sampled tray**
   in each round (common random numbers), which makes the comparison far less noisy than
   independent samples. A tray that can't be fully placed scores
   `-loss_factor * |V(empty board)|` (default factor 2).
3. Play the candidate with the highest `w_points * points_now + mean(next-turn value)`.

The loop stops after `--samples N` rounds (deterministic) or when `--budget-ms` runs out
(default 100 ms, at least 2 rounds). `--depth 2` also samples a second tray after the
best `depth2_k` replies to the first. The bot never sees the real generator's RNG.
Its model defaults to the piece-file weights.

That is `--mode mc`, the lookahead as specified. Two more modes came out of the
Stage 4 experiments:
* `--mode exact`: no sampling. For each of the top K candidates, compute **exactly** the
  probability `p_dead` that the next tray cannot be fully placed, summed over all 9,139
  tray multisets (37 pieces, multinomial weights 1/3/6) under the bot's model. Then
  play the candidate with the highest `value - loss_factor * |V(empty)| * p_dead`.
  Feasibility uses a dedicated DFS (`feasible.rs`) that stops at the first working order,
  checks pairs before triples, and skips the slower path when no line can clear. It agrees
  with the full search on 3,000 random cases. It costs about 0.5–1.6 ms per candidate.
* `--mode hybrid`: Monte Carlo stratified by `p_dead`. Sampled trays that turn out to be
  dead are discarded, and the estimate is `(1 - p_dead) * mean(alive samples) + p_dead * loss`.
  Sampling noise then affects only the survivable part.

### Other design choices
* "Moves survived" is reported both as placements and as trays.
* `--max-trays` caps a game (reported as "capped"). It is off by default and only used to bound tuning cost.
* `.cargo/config.toml` builds for `x86-64-v3` (POPCNT/BMI/AVX2, any x86 CPU since 2013),
  which made everything about 25% faster. Delete that file for older CPUs.
* No `unsafe` anywhere.

## Editing the piece set
Each `[[piece]]` in `pieces.toml` has a `name`, a `shape` (rows of `#`/`.`, trimmed
automatically), an optional `weight` (default 1) and an optional `critical` flag.
Every orientation is a separate piece. To match the real game, delete or add entries and
set weights to the observed frequencies, then re-run `bbot tune` (the evaluation's fit
features use the weights as probabilities). Pieces can be up to 8x8. The fast fit path
handles up to 5 rows and 32 distinct row patterns, with an automatic fallback beyond
that. Load a different file with `--pieces FILE`.

## Playing on a connected iPhone

`tools/play.py` plays Triumph's version of the game ("Block Party", 6-minute timer) through
WebDriverAgent (see [../phone/](../phone/)). Start `../phone/start.sh`, open a practice game,
then:

```sh
python3 -m venv .venv && .venv/bin/pip install opencv-python numpy
cd tools && ../.venv/bin/python play.py            # --trays N, --log DIR, --careful, --probe
```

It reads the board and tray from the MJPEG stream, solves each tray once and drops the three
pieces back to back, then waits only for the next tray. Measured on an iPhone 15 Pro:

* **Dragging.** A picked-up piece grows to board size and is drawn above the finger, and moves
  further than the finger does. Grabbed at its tray centre, its drawn centre is
  `x = grab_x + 6.72 + 0.9665 d + 2.66e-4 d|d|` (with `d = finger_x - grab_x`) and
  `y = -1145.35 + 1.93933 fy - 2.44e-4 fy²` (+26.9 for one-row pieces), within ~3 px.
  It snaps to the nearest cells on release. Releasing at the tray does not cancel a drag
  (the piece is still over the bottom rows); releasing near the bottom of the screen does.
* **Reading.** After a combo a "STREAK" banner covers part of the board. Cells it covers are
  treated as unreadable and the solver's predicted board is used until it is gone.
* **Speed.** Solving takes ~1 ms. Each drag is one WebDriverAgent request: ~0.5 s, or ~1.1 s
  while the game animates a line clear or the STREAK banner (XCTest waits for the busy app;
  iOS Reduce Motion does not change this). Several drags in one W3C action sequence put the
  pieces in the wrong place. A full practice game: 132 trays, 392 blocks, a 154-line streak,
  score 210,503.
* **Possible speed-up (not done).** When the order of a tray's placements does not matter
  (no earlier piece relies on space freed by a clear), drop the line-clearing piece last, so
  the clear animation plays after the final drag instead of slowing the next ones. That saves
  up to ~1 s on such trays.

## `solve` input format and future screen-capture integration
```
// comments start with // or ;
#######.        <- 8 board rows ('.'/'_'/'0' empty, '#'/'x'/'1' filled)
######..
...
pieces: O3 I5v  <- piece names, and/or ASCII shapes as blank-line separated blocks:

#.
##
```
Shapes that aren't in the set are accepted (added with weight 0). `--streak N
--since-clear M` gives the current combo state. `--json` prints every step's piece,
tray slot, anchor, the **absolute cells covered**, cleared lines, points and the board after.
A future capture pipeline (screenshot, then grid and tray recognition) only needs to
produce this text, or call `bbot::solve::{parse_puzzle, solve_puzzle}` directly, and map
the returned cells to drag gestures.
