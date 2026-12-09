# Klondike bot (draw 3, unlimited redeals)

Given a Klondike position, returns the line of play that maximises the probability of
winning. The stock order and all face-up cards must be known. Face-down tableau cards
can be known or unknown (`"??"`).

## Build and run

```
cargo build --release
target/release/solitaire serve --port 8080          # HTTP endpoint
target/release/solitaire best-move position.json    # one-off, prints JSON
target/release/solitaire deal --seed 5              # example position (fresh random deal)
target/release/solitaire selfplay --games 50 --time-ms 1000   # benchmark without seeing face-down cards
target/release/solitaire bench-solve --games 200    # full-knowledge solver benchmark
```

Options: `--time-ms` (default 1000), `--threads` (default: all cores), `--exact-max` (largest number
of unknown cards that gets the exact search, default 6), `--max-lines` (lines compared in sampled
mode, default 40), `--any-stock` (see "Cycling the stock less"). `selfplay` also takes `--verbose` and `--no-reference` (skips the
full-knowledge solve of each deal used for comparison).

### HTTP

`POST /best-move` with a position JSON in the body. `GET /health` returns `{"status":"ok"}`.

```
curl -s -X POST localhost:8080/best-move -H "Content-Type: application/json" -d @position.json
```

## Position format

```json
{
  "foundation": ["3H", "AS"],
  "tableau": [
    {"hidden": 0,            "up": ["KS", "QH", "JC"]},
    {"hidden": 1,            "up": ["9D"]},
    {"hidden": ["??", "5D"], "up": ["8C"]},
    {"hidden": 3,            "up": ["2C"]},
    {"hidden": 4,            "up": ["7H"]},
    {"hidden": 5,            "up": ["QS"]},
    {"hidden": 6,            "up": ["4D"]}
  ],
  "waste": ["8C", "2D", "KH"],
  "stock": ["4S", "JD", "..."],
  "time_ms": 1000
}
```

* `foundation`: the top card of each non-empty foundation pile.
* `tableau`: exactly 7 columns, listed left to right.
  * `hidden`: the face-down cards, either as a count (all unknown) or as a list from bottom
    to top. Each entry is a card or `"??"`.
  * `up`: the face-up cards from bottom to top. The last one is the card you can move.
* `waste`: the face-up waste pile, bottom to top. The last one is the playable card.
* `stock`: the face-down stock, in the order the cards come out. With draw 3, the first
  three listed are flipped next and the third of them lands on top.
  To learn the stock, click through it once at the start. With unlimited redeals this costs
  nothing.
* Card names: rank `A 2 … 10 J Q K` (or `T` for ten) plus suit `H D C S`, e.g. `10D`, `QS`.
* The 52 cards must add up: every card not visible and not a known face-down card is
  treated as one of the unknown face-down cards.

## Response

```json
{
  "status": "ok",
  "mode": "sampled",
  "win_probability": 0.62,
  "win_probability_range": [0.58, 0.66],
  "std_error": 0.03,
  "next_action": {"type": "draw", "times": 2, "text": "Click the stock 2 times until 7H is on top of the waste"},
  "line": [ ... every action up to and including the one that turns over a face-down card ... ],
  "after_line": "Play the whole line; it turns over the face-down card in column 3. Then ask again with that card filled in.",
  "candidates": [ ... the best alternatives, with their scores ... ],
  "notes": [ ... ]
}
```

Play the whole `line`, fill in the newly turned card, and ask again. Every move in the line
is fully determined, because the only new information in the game comes from turning over
a face-down card.

`mode`:

| mode | meaning |
|---|---|
| `solved` | All cards known; `line` wins the game. |
| `exact` | At most `--exact-max` unknown cards. The line is optimal over every arrangement of the unknown cards, and `win_probability` is exact (within the rules engine's pruning, see below). |
| `sampled` | Many unknown cards. Arrangements are sampled; see the notes below on how to read the numbers. |
| `lost` | The game provably cannot be won (or no unknown card can ever be turned over). |
| `won` | Already won. |

## How it works

1. **Rules engine** (`state.rs`). Draw 3 with unlimited redeals. Any stock card you can reach by
   clicking is treated as directly playable, and the clicks are added back when moves are
   described. Columns are interchangeable for hashing. Moves that provably cannot help are
   pruned (see the next section).
2. **Full-knowledge solver** (`solver.rs`). Depth-first search with a transposition table.
   Using Tarjan's strongly-connected-components bookkeeping, positions proven lost or won
   stay cached across many queries without risking wrong answers from cycles.
3. **Information structure** (`closure.rs`). The stock is known, so the only new
   information is a face-down card being turned over. Every decision is therefore "which
   unknown card to turn over next, reached by which line". The bot lists every distinct
   position at the moment of the next flip. It then drops lines that make a move that
   could wait until after the flip, because seeing a card earlier never hurts.
4. **Exact mode** (`exact.rs`), used with up to 6 unknown cards. Expectimax over all `u!`
   equally likely arrangements. Each line gets a full-knowledge upper bound, which prunes
   lines and often proves the best one optimal straight away.
5. **Sampled mode** (`bot.rs`). Samples random arrangements of the unknown cards and solves
   each with full knowledge, scoring every candidate line on the same samples. The candidates
   are the few shortest lines through to the next flip for each possible first move (up to
   about 40 lines). Clearly worse candidates are dropped as evidence comes in. Node limits per
   solve scale with the time left. Runs on all cores until the time budget is spent.

The exact mode is only tried when (#lines × #arrangements) fits the budget. If it doesn't
finish within 60% of the budget, the bot uses sampling for the rest.

### Reading the numbers in sampled mode

* After the coming flip, the sampled estimate assumes perfect knowledge of the remaining
  face-down cards. That makes `win_probability` **optimistic**: it is an upper-bound style
  estimate, not the true chance. The *ranking* of moves is what matters. The exact mode
  has no such bias.
* Some samples are too hard for the per-sample node limit (common at the very start of a
  game). They count as half a win. `win_probability_range` shows the value if they were
  all losses or all wins.

### Pruning rules (soundness)

All of these are provably safe except the partial-run rule:

* A tableau card is moved to the foundation automatically when no card left outside the
  foundations could ever need it as a host (both opposite-colour cards one rank lower are
  on the foundations, and the same-colour twin two ranks lower is too).
* A card is only moved down from the foundation if some card that could be built under it
  is still out. Cards covered by the previous rule are never moved down.
* A whole column is only emptied if some king could use the empty column.
* A king is moved into an empty column only from a position where that actually changes
  something.
* **Partial-run rule (near-sound):** part of a face-up run is only moved if the uncovered card
  can then go to the foundation, or the moved card's same-colour twin could use the uncovered
  card. A line that needs a deeply buried twin to come back off the foundation is not considered.
  lonelybot makes a similar trade-off.

## Performance (28-core machine)

See `BENCHMARKS.md`.

## Playing on a connected iPhone

`tools/play.py` plays Triumph's practice Klondike through WebDriverAgent (see `phone/start.sh`).
Start a practice game, then run it from this folder: `python tools/play.py`.

* **Reading the screen** (`tools/vision.py`): cards are recognised from their corner glyphs,
  matched against labelled examples in `tools/glyphs.json`. The 9 examples are the 6 examples
  rotated by 180°.
* **Learning the stock**: the bot clicks through the stock once. Only the top card of each draw
  shows its suit; the two under it show rank and colour. Their suit is deduced when the other suit
  of that rank and colour has been seen, and guessed otherwise. A wrong guess is corrected when the
  card reaches the top of the waste (after a draw, or when the card above it is played), and the
  bot asks the solver again.
* **Probing**: the game lets you undo your last action. When a column's face-up cards can legally
  move, the bot moves them, reads the card that turns over and undoes, so the solver gets that
  face-down card as known.
* **Moves**: drags, except moves to the foundation, which are a tap on the card. After every action
  the bot reads the screen again and asks the solver again if anything differs from the plan.
* Once no face-down card is left the game often plays the rest by itself (in one game it waited
  until the stock was played down further). So at that point the bot waits 3 s for the game to
  finish (only once; after that it just checks the screen after each move), and keeps playing if
  it doesn't. Don't press FINISH: it ends the game and submits the
  current score without playing the remaining cards.

First full runs: won with 4,717 points (137 s time bonus) and, with the stock tie-break below,
5,013 points (163 s time bonus), each in about 2 minutes of play. A third game was also won
(4,399) after a restart mid-game to fix two reader bugs. Open issue:
a drag started while a card is still turning over is occasionally taken as a tap, which lets the
game pick the target column.

### Cycling the stock less

The rules engine treats every stock card you can reach by clicking as playable, so a line that
goes round the whole stock scores the same as one that doesn't. On the phone each click takes
about 0.4 s, and after 4 free passes each redeal costs 30 points. So among candidate lines within
one standard error of the best (at least 0.5%; exactly equal in exact mode), the bot picks the
one with the fewest redeals, then the fewest clicks (`stock_cost` in `bot.rs`). `--any-stock`
turns this off. Self-play, 40 deals at 300 ms per decision:

| | redeals per game | clicks per game | wins |
|---|---|---|---|
| default | 5.8 | 43 | 21 |
| `--any-stock` | 8.3 | 61 | 19 |

Once every card is known (`solved`), the line is still the first win the search finds, not the
one with the fewest redeals.
