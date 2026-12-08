use brick::physics::{simulate, Rects, SimOptions};
use brick::{Board, Geometry};

fn board(cells: &[((usize, usize), u32)]) -> Board {
    let mut b = Board::default();
    for &((r, c), hp) in cells {
        b.hp[r][c] = hp;
    }
    b
}

/// First volley of the 14-22-27 recording: 12 balls at 22.28 degrees from x = 528.2.
/// The recorded result: 16 points, and the board below (rows as seen before the next shift).
#[test]
fn reproduces_recorded_volley() {
    let g = Geometry::default();
    let rects = Rects::new(&g);
    let b = board(&[
        ((1, 0), 19), ((1, 2), 19), ((1, 5), 19), ((2, 1), 11), ((2, 2), 17), ((3, 3), 7),
        ((3, 4), 15), ((4, 4), 8), ((5, 5), 6), ((5, 6), 12), ((6, 6), 10), ((7, 6), 2),
    ]);
    let o = simulate(&g, &rects, &b, 528.2, 12, 22.27629475976101, SimOptions::default(), None, None);
    assert_eq!(o.damage, 16);
    // next turn's rows 2..7 = this board's rows 1..6
    let expect = board(&[
        ((1, 0), 19), ((1, 2), 19), ((1, 5), 19), ((2, 1), 11), ((2, 2), 17), ((3, 3), 5),
        ((3, 4), 15), ((4, 4), 6), ((5, 5), 6), ((5, 6), 12),
    ]);
    assert_eq!(o.board, expect);
    // landing is the least precise part of the model (median error ~4 px, up to ~15 px)
    assert!((o.land_x - 352.1).abs() < 20.0, "land_x {}", o.land_x);
}

#[test]
fn empty_board_straight_up_returns_to_launcher() {
    let g = Geometry::default();
    let rects = Rects::new(&g);
    let o = simulate(&g, &rects, &Board::default(), 400.0, 5, 90.0, SimOptions::default(), None, None);
    assert_eq!(o.damage, 0);
    assert!((o.land_x - 400.0).abs() < 1e-6);
    assert!(!o.truncated);
}

#[test]
fn damage_equals_hp_removed_and_all_balls_land() {
    let g = Geometry::default();
    let rects = Rects::new(&g);
    let mut b = Board::default();
    for r in 1..7 {
        for c in 0..7 {
            if (r * 7 + c) % 3 != 0 {
                b.hp[r][c] = 1 + ((r * 13 + c * 7) % 17) as u32;
            }
        }
    }
    for i in 0..300 {
        let a = 8.0 + 164.0 * i as f64 / 300.0;
        let o = simulate(&g, &rects, &b, 589.5, 25, a, SimOptions::default(), None, None);
        assert_eq!(o.damage, b.total_hp() - o.board.total_hp(), "angle {a}");
        assert!(!o.truncated, "angle {a} truncated");
    }
}
