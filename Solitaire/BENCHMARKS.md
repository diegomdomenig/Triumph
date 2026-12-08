# Benchmarks

Machine: 28 hardware threads, Windows, `cargo build --release`.

## Playing without seeing face-down cards (`selfplay`)

Random deals. The bot knows the stock order and the face-up cards. Face-down cards are
unknown until turned over. Each decision gets the stated time budget.

| budget per decision | games | won | 95% CI | slowest decision |
|---|---|---|---|---|
| 1000 ms | 60 (seeds 3000–3059) | 29 (48.3%) | ± 12.6% | 1033 ms |
| 150 ms | 150 (seeds 2000–2149) | 66 (44.0%) | ± 7.9% | — |

In the 1000 ms run, 49 of the 56 deals that could be resolved were winnable with full
knowledge, and the bot won 28 of those 49. Average decision time was 830 ms, and a game
needs about 16 decisions.

For reference, lonelybot reports 47.6% ± 0.8% for its own random-play Klondike draw-3 setup.
Its notes don't say whether the stock is known there, so the two numbers are only roughly
comparable.

Line selection, compared on the same 150 deals at 150 ms:

* comparing full lines directly (now the default): 66 wins.
* choosing the first move, then the line: 60 wins.
* won only by the first: 19 deals; won only by the second: 13.

Reproduce with:

```
target/release/solitaire selfplay --games 60 --seed 3000 --time-ms 1000
```

## Full-knowledge solver (`bench-solve`)

400 random deals (seeds 1000–1399), with every card known:

| node limit | won | lost | unresolved | median time |
|---|---|---|---|---|
| 20 000 | 247 | 29 | 124 | 0.4 ms |
| 200 000 | 283 | 39 | 78 | 0.6 ms |

Without a limit, about 82% of deals are winnable, which matches Solvitaire and lonelybot.
Proving that a fresh deal is lost is the expensive part. Positions later in the game are much smaller.
