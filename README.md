# Triumph

Bots that play mobile puzzle games as well as possible. Each folder is a separate Rust project with its own README.

| folder | game | what the bot does |
|---|---|---|
| [BlockBlast](BlockBlast/) | Block Blast (8x8 block placement) | Searches every order and position for the 3-piece tray, scores boards with CMA-ES-tuned weights, and looks ahead at the next tray with Monte Carlo sampling |
| [BrickBreaker](BrickBreaker/) | Brick Breaker | Picks the launch angle with the best expected score, using a physics engine calibrated against recordings of the real game |
| [Solitaire](Solitaire/) | Klondike (draw 3) | Finds the line of play most likely to win, including positions with face-down cards |

To build a project, open its folder and run `cargo build --release`.
