use bbot::board::Board;
use bbot::eval::{EvalWeights, Evaluator};
use bbot::piece::{PieceId, PieceSet};
use bbot::scoring::{Combo, ScoreConfig};
use bbot::search::TraySearch;
use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};

/// A clustered, half-full board (typical mid-game shape).
const HALF: &str = "
#######.
######..
#####...
###.#...
###.....
##....##
#.....##
.....###";

/// A fragmented board with ~half the cells filled.
const FRAGMENTED: &str = "
##..##..
###.#...
#....##.
..##..##
##.#..#.
#..###..
.##..#.#
###..##.";

const NEARLY_FULL: &str = "
#######.
##.#####
####.###
.###.###
###.####
#####.##
######.#
#..###..";

fn bench_search(c: &mut Criterion) {
    let set = PieceSet::default_set();
    let sc = ScoreConfig::default();
    let id = |n: &str| -> PieceId { set.by_name(n).unwrap() };
    let boards = [
        ("empty", Board::EMPTY),
        ("half", Board::parse(HALF).unwrap()),
        ("fragmented", Board::parse(FRAGMENTED).unwrap()),
        ("nearly_full", Board::parse(NEARLY_FULL).unwrap()),
    ];
    let trays: [(&str, [PieceId; 3]); 3] = [
        ("mixed", [id("T4up"), id("I3v"), id("O2")]),
        ("big", [id("O3"), id("I5h"), id("V5a")]),
        ("small", [id("dot"), id("I2h"), id("V3a")]),
    ];
    for (name, weights) in [("full_eval", EvalWeights::hand()), ("basic_eval", EvalWeights::basic())] {
        let ev = Evaluator::new(&set, weights);
        let mut g = c.benchmark_group(format!("tray_search/{name}"));
        for (bname, board) in &boards {
            assert!(!board.has_full_line(), "{bname}");
            for (tname, tray) in &trays {
                let pieces: Vec<(u8, PieceId)> = tray.iter().enumerate().map(|(i, &p)| (i as u8, p)).collect();
                let mut s = TraySearch::new();
                g.bench_with_input(BenchmarkId::new(*bname, tname), &pieces, |b, pieces| {
                    b.iter(|| s.search(black_box(*board), Combo::default(), pieces, &set, &sc, &ev, 1))
                });
            }
        }
        g.finish();
    }

    let ev = Evaluator::new(&set, EvalWeights::hand());
    let mut g = c.benchmark_group("eval");
    for (bname, board) in &boards {
        g.bench_with_input(BenchmarkId::new("board_value", bname), board, |b, board| {
            b.iter(|| ev.board_value(black_box(board.0)))
        });
    }
    g.finish();

    let mut g = c.benchmark_group("dead_tray_probability");
    for (bname, board) in &boards {
        g.bench_with_input(BenchmarkId::from_parameter(bname), board, |b, board| {
            b.iter(|| bbot::feasible::dead_tray_probability(black_box(board.0), &set, &set.probs))
        });
    }
    g.finish();

    // Cost of each feature group (other groups switched off via zero weights).
    let mut g = c.benchmark_group("eval_parts");
    let half = Board::parse(HALF).unwrap().0;
    type Tweak = fn(&mut EvalWeights);
    let parts: [(&str, Tweak); 5] = [
        ("empty_rough_only", |_| {}),
        ("fit", |w| w.fit_any = 1.0),
        ("regions", |w| w.regions = 1.0),
        ("isolated", |w| w.isolated1 = 1.0),
        ("near_lines", |w| w.near_lines1 = 1.0),
    ];
    for (name, f) in parts {
        let mut w = EvalWeights::zero();
        w.empty_cells = 1.0;
        f(&mut w);
        let ev = Evaluator::new(&set, w);
        g.bench_function(name, |b| b.iter(|| ev.board_value(black_box(half))));
    }
    g.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default().sample_size(30).measurement_time(std::time::Duration::from_secs(2)).warm_up_time(std::time::Duration::from_millis(500));
    targets = bench_search
}
criterion_main!(benches);
