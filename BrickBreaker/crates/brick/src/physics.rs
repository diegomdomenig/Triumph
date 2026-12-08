//! Volley simulation: exact continuous collision of circular balls with walls, ceiling and
//! axis-aligned blocks (rounded-corner Minkowski sums), processed as a time-ordered event queue.
//!
//! Balls never collide with each other; they interact only through blocks losing hp. Each ball
//! carries its next collision; when a block is destroyed, only balls whose next collision was
//! that block are rescheduled (removing a block can only postpone a ball's next event).
//! The result matches stepping every 60 Hz frame with continuous collision (tools/sim.py).

use crate::board::Board;
use crate::geometry::{Geometry, COLS, ROWS};
use crate::rng::Rng;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

#[derive(Clone, Debug)]
pub struct Outcome {
    /// Total hits (= hp removed = points scored).
    pub damage: u64,
    /// Board after the volley (before the shift / spawn).
    pub board: Board,
    /// Where the first ball landed: the next launch position.
    pub land_x: f64,
    /// Frames from the first launch until the last ball landed.
    pub frames: f64,
    /// True if the volley hit the time cap (some ball never came down).
    pub truncated: bool,
    /// Collision events processed.
    pub events: u64,
}

/// Optional event log for validation against recordings.
#[derive(Clone, Debug, Default)]
pub struct Trace {
    /// (time in frames, ball, x, y) after every event, launch included.
    pub points: Vec<(f64, u32, f64, f64)>,
    /// (time, ball, row, col) of every block hit.
    pub hits: Vec<(f64, u32, u8, u8)>,
}

#[derive(Clone, Copy, Debug)]
pub struct SimOptions {
    /// Launch time of ball 0 in frames.
    pub t_offset: f64,
    /// Std-dev (degrees) of a random rotation applied to corner-hit normals. Models the
    /// sub-pixel contact behaviour of the real engine, which the video cannot resolve.
    pub corner_noise_deg: f64,
}

impl Default for SimOptions {
    fn default() -> Self {
        SimOptions { t_offset: 0.0, corner_noise_deg: 0.0 }
    }
}

const KIND_NONE: u8 = 0;
const KIND_WALL_X: u8 = 1;
const KIND_CEIL: u8 = 2;
const KIND_FLOOR: u8 = 3;
const KIND_BLOCK: u8 = 4;

#[inline]
fn ray_box(px: f64, py: f64, dx: f64, dy: f64, x0: f64, y0: f64, x1: f64, y1: f64) -> Option<(f64, f64, f64)> {
    let (mut tmin, mut tmax) = (f64::NEG_INFINITY, f64::INFINITY);
    let (mut nx, mut ny) = (0.0, 0.0);
    if dx.abs() < 1e-15 {
        if px <= x0 || px >= x1 {
            return None;
        }
    } else {
        let inv = 1.0 / dx;
        let (mut t1, mut t2) = ((x0 - px) * inv, (x1 - px) * inv);
        let mut n = -1.0;
        if t1 > t2 {
            std::mem::swap(&mut t1, &mut t2);
            n = 1.0;
        }
        if t1 > tmin {
            tmin = t1;
            nx = n;
            ny = 0.0;
        }
        tmax = tmax.min(t2);
    }
    if dy.abs() < 1e-15 {
        if py <= y0 || py >= y1 {
            return None;
        }
    } else {
        let inv = 1.0 / dy;
        let (mut t1, mut t2) = ((y0 - py) * inv, (y1 - py) * inv);
        let mut n = -1.0;
        if t1 > t2 {
            std::mem::swap(&mut t1, &mut t2);
            n = 1.0;
        }
        if t1 > tmin {
            tmin = t1;
            nx = 0.0;
            ny = n;
        }
        tmax = tmax.min(t2);
    }
    if tmin > tmax || tmin < -1e-7 || (nx == 0.0 && ny == 0.0) {
        return None;
    }
    Some((tmin, nx, ny))
}

#[inline]
fn ray_circle(px: f64, py: f64, dx: f64, dy: f64, cx: f64, cy: f64, r: f64) -> Option<(f64, f64, f64)> {
    let (fx, fy) = (px - cx, py - cy);
    let b = fx * dx + fy * dy;
    if b >= 0.0 {
        return None;
    }
    let c = fx * fx + fy * fy - r * r;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let t = -b - disc.sqrt();
    if t < -1e-7 {
        return None;
    }
    let (hx, hy) = (px + t * dx - cx, py + t * dy - cy);
    Some((t, hx / r, hy / r))
}

/// First contact (distance along the unit ray, outward normal) with a block's rounded
/// Minkowski sum, or None. `limit` lets the caller skip blocks that cannot beat the best hit.
#[inline]
fn ray_block(px: f64, py: f64, dx: f64, dy: f64, rect: [f64; 4], r: f64, limit: f64) -> Option<(f64, f64, f64)> {
    let [x0, y0, x1, y1] = rect;
    // reject: expanded box not reached within `limit`
    let (ex0, ey0, ex1, ey1) = (x0 - r, y0 - r, x1 + r, y1 + r);
    let qx = px + dx * limit;
    let qy = py + dy * limit;
    if px.max(qx) < ex0 || px.min(qx) > ex1 || py.max(qy) < ey0 || py.min(qy) > ey1 {
        return None;
    }
    let mut best: Option<(f64, f64, f64)> = None;
    let mut take = |h: Option<(f64, f64, f64)>| {
        if let Some(h) = h {
            if best.map_or(true, |b| h.0 < b.0) {
                best = Some(h);
            }
        }
    };
    take(ray_box(px, py, dx, dy, x0 - r, y0, x1 + r, y1));
    take(ray_box(px, py, dx, dy, x0, y0 - r, x1, y1 + r));
    take(ray_circle(px, py, dx, dy, x0, y0, r));
    take(ray_circle(px, py, dx, dy, x1, y0, r));
    take(ray_circle(px, py, dx, dy, x0, y1, r));
    take(ray_circle(px, py, dx, dy, x1, y1, r));
    best
}

/// Unit launch direction for an elevation angle in degrees (0 = right, 90 = straight up).
#[inline]
pub fn direction(angle_deg: f64) -> (f64, f64) {
    let a = angle_deg.to_radians();
    (a.cos(), -a.sin())
}

#[derive(Clone, Copy, Debug)]
struct Ball {
    x: f64,
    y: f64,
    dx: f64,
    dy: f64,
    /// time (frames) of (x, y)
    t: f64,
    // scheduled event
    ev_t: f64,
    ev_kind: u8,
    ev_cell: u8,
    ev_nx: f64,
    ev_ny: f64,
    version: u32,
    done: bool,
    // last reflection, to resolve simultaneous contacts (ball wedged between two surfaces)
    last_t: f64,
    last_nx: f64,
    last_ny: f64,
    in_dx: f64,
    in_dy: f64,
    streak: u32,
}

impl Ball {
    /// Reflect about normal n. Contacts at the same instant as the previous one are resolved
    /// together, as a rigid-body solver would: the direction the ball arrived with is reflected
    /// about the combined normal (and pushed straight out if that still points inward).
    #[inline]
    fn reflect(&mut self, nx: f64, ny: f64) {
        if self.streak > 0 && (self.t - self.last_t).abs() < 1e-9 {
            self.streak += 1;
            let (mut cx, mut cy) = (nx + self.last_nx, ny + self.last_ny);
            let l = (cx * cx + cy * cy).sqrt();
            if l < 1e-9 {
                cx = nx;
                cy = ny;
            } else {
                cx /= l;
                cy /= l;
            }
            let dot = self.in_dx * cx + self.in_dy * cy;
            let (mut dx, mut dy) = (self.in_dx - 2.0 * dot * cx, self.in_dy - 2.0 * dot * cy);
            if self.streak > 6 || dx * nx + dy * ny < 0.0 || dx * self.last_nx + dy * self.last_ny < 0.0 {
                dx = cx;
                dy = cy;
            }
            self.dx = dx;
            self.dy = dy;
        } else {
            self.streak = 1;
            self.in_dx = self.dx;
            self.in_dy = self.dy;
            let dot = self.dx * nx + self.dy * ny;
            self.dx -= 2.0 * dot * nx;
            self.dy -= 2.0 * dot * ny;
        }
        // renormalise against drift
        let l = (self.dx * self.dx + self.dy * self.dy).sqrt();
        self.dx /= l;
        self.dy /= l;
        self.last_t = self.t;
        self.last_nx = nx;
        self.last_ny = ny;
    }
}

#[derive(Clone, Copy, PartialEq)]
struct Ev {
    t: f64,
    ball: u32,
    version: u32,
}
impl Eq for Ev {}
impl Ord for Ev {
    fn cmp(&self, o: &Self) -> Ordering {
        // min-heap on (t, ball)
        o.t.total_cmp(&self.t).then_with(|| o.ball.cmp(&self.ball))
    }
}
impl PartialOrd for Ev {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

/// Precomputed block rectangles for the whole grid.
pub struct Rects {
    rects: [[[f64; 4]; COLS]; ROWS],
}

impl Rects {
    pub fn new(g: &Geometry) -> Self {
        let mut rects = [[[0.0; 4]; COLS]; ROWS];
        for (r, row) in rects.iter_mut().enumerate() {
            for (c, cell) in row.iter_mut().enumerate() {
                *cell = g.block_rect(r, c);
            }
        }
        Rects { rects }
    }
}

#[inline]
fn schedule(g: &Geometry, rects: &Rects, board: &Board, alive: &[u8], b: &mut Ball) {
    let r = g.radius;
    let (x, y, dx, dy) = (b.x, b.y, b.dx, b.dy);
    let mut best = f64::INFINITY;
    let mut kind = KIND_NONE;
    let (mut nx, mut ny) = (0.0, 0.0);
    let mut cell = 0u8;
    if dx < 0.0 {
        let t = (g.left + r - x) / dx;
        if t < best {
            best = t.max(0.0);
            kind = KIND_WALL_X;
        }
    } else if dx > 0.0 {
        let t = (g.right - r - x) / dx;
        if t < best {
            best = t.max(0.0);
            kind = KIND_WALL_X;
        }
    }
    if dy < 0.0 {
        let t = (g.ceiling + r - y) / dy;
        if t < best {
            best = t.max(0.0);
            kind = KIND_CEIL;
        }
    } else if dy > 0.0 {
        let t = (g.floor_y - y) / dy;
        if t < best {
            best = t.max(0.0);
            kind = KIND_FLOOR;
        }
    }
    for &k in alive {
        let (rr, cc) = ((k as usize) / COLS, (k as usize) % COLS);
        if board.hp[rr][cc] == 0 {
            continue;
        }
        if let Some((t, hx, hy)) = ray_block(x, y, dx, dy, rects.rects[rr][cc], r, best) {
            if t < best && dx * hx + dy * hy < 0.0 {
                best = t.max(0.0);
                kind = KIND_BLOCK;
                nx = hx;
                ny = hy;
                cell = k;
            }
        }
    }
    b.ev_t = b.t + best / g.speed;
    b.ev_kind = kind;
    b.ev_cell = cell;
    b.ev_nx = nx;
    b.ev_ny = ny;
}

/// Simulate one volley of `n_balls` fired from `launch_x` at `angle_deg`.
pub fn simulate(
    g: &Geometry,
    rects: &Rects,
    board: &Board,
    launch_x: f64,
    n_balls: u32,
    angle_deg: f64,
    opt: SimOptions,
    mut rng: Option<&mut Rng>,
    mut trace: Option<&mut Trace>,
) -> Outcome {
    let mut b = *board;
    let mut alive: Vec<u8> = Vec::with_capacity(ROWS * COLS);
    for r in 0..ROWS {
        for c in 0..COLS {
            if b.hp[r][c] > 0 {
                alive.push((r * COLS + c) as u8);
            }
        }
    }
    let (ux, uy) = direction(angle_deg);
    let n = n_balls as usize;
    let mut balls: Vec<Ball> = Vec::with_capacity(n);
    let mut heap = BinaryHeap::with_capacity(n + 8);
    for i in 0..n {
        let mut ball = Ball {
            x: launch_x,
            y: g.launch_y,
            dx: ux,
            dy: uy,
            t: opt.t_offset + i as f64 * g.interval,
            ev_t: 0.0,
            ev_kind: 0,
            ev_cell: 0,
            ev_nx: 0.0,
            ev_ny: 0.0,
            version: 0,
            done: false,
            last_t: f64::NEG_INFINITY,
            last_nx: 0.0,
            last_ny: 0.0,
            in_dx: ux,
            in_dy: uy,
            streak: 0,
        };
        schedule(g, rects, &b, &alive, &mut ball);
        if let Some(tr) = trace.as_deref_mut() {
            tr.points.push((ball.t, i as u32, ball.x, ball.y));
        }
        heap.push(Ev { t: ball.ev_t, ball: i as u32, version: 0 });
        balls.push(ball);
    }
    let mut damage = 0u64;
    let mut land: Option<(f64, f64)> = None;
    let mut remaining = n;
    let mut last_t = 0.0f64;
    let t_cap = opt.t_offset + g.max_frames;
    let mut events = 0u64;
    while let Some(ev) = heap.pop() {
        let i = ev.ball as usize;
        if balls[i].done || balls[i].version != ev.version {
            continue;
        }
        if ev.t > t_cap || events > 2_000_000 {
            break;
        }
        events += 1;
        let ball = &mut balls[i];
        let dist = (ball.ev_t - ball.t) * g.speed;
        ball.x += ball.dx * dist;
        ball.y += ball.dy * dist;
        ball.t = ball.ev_t;
        last_t = ball.t;
        match ball.ev_kind {
            KIND_WALL_X => {
                let nx = if ball.dx > 0.0 { -1.0 } else { 1.0 };
                ball.reflect(nx, 0.0);
            }
            KIND_CEIL => ball.reflect(0.0, 1.0),
            KIND_FLOOR => {
                ball.done = true;
                remaining -= 1;
                if land.map_or(true, |(t, _)| ball.t < t) {
                    land = Some((ball.t, ball.x));
                }
                if let Some(tr) = trace.as_deref_mut() {
                    tr.points.push((ball.t, i as u32, ball.x, ball.y));
                }
                if remaining == 0 {
                    break;
                }
                continue;
            }
            KIND_BLOCK => {
                let (mut nx, mut ny) = (ball.ev_nx, ball.ev_ny);
                if opt.corner_noise_deg > 0.0 && nx != 0.0 && ny != 0.0 {
                    if let Some(rng) = rng.as_deref_mut() {
                        let th = (rng.normal() * opt.corner_noise_deg).to_radians();
                        let (s, c) = th.sin_cos();
                        let (ax, ay) = (nx * c - ny * s, nx * s + ny * c);
                        // keep the normal pointing against the incoming direction
                        if ball.dx * ax + ball.dy * ay < 0.0 {
                            nx = ax;
                            ny = ay;
                        }
                    }
                }
                ball.reflect(nx, ny);
                let k = ball.ev_cell as usize;
                let (rr, cc) = (k / COLS, k % COLS);
                b.hp[rr][cc] -= 1;
                damage += 1;
                if let Some(tr) = trace.as_deref_mut() {
                    tr.hits.push((ball.t, i as u32, rr as u8, cc as u8));
                }
                if b.hp[rr][cc] == 0 {
                    alive.retain(|&a| a as usize != k);
                    // balls heading for this block must be rescheduled
                    for j in 0..n {
                        if j == i {
                            continue;
                        }
                        let o = &mut balls[j];
                        if !o.done && o.ev_kind == KIND_BLOCK && o.ev_cell as usize == k {
                            schedule(g, rects, &b, &alive, o);
                            o.version += 1;
                            heap.push(Ev { t: o.ev_t, ball: j as u32, version: o.version });
                        }
                    }
                }
            }
            _ => {
                // no event: cannot happen inside a closed field
                ball.done = true;
                remaining -= 1;
                continue;
            }
        }
        let ball = &mut balls[i];
        if let Some(tr) = trace.as_deref_mut() {
            tr.points.push((ball.t, i as u32, ball.x, ball.y));
        }
        schedule(g, rects, &b, &alive, ball);
        ball.version += 1;
        heap.push(Ev { t: ball.ev_t, ball: i as u32, version: ball.version });
    }
    let truncated = remaining > 0;
    let land_x = g.clamp_launch_x(land.map(|(_, x)| x).unwrap_or(launch_x));
    Outcome { damage, board: b, land_x, frames: last_t - opt.t_offset, truncated, events }
}

/// Ball positions at a given time from a trace (for frame-by-frame comparison).
pub fn positions_at(trace: &Trace, g: &Geometry, n_balls: u32, t: f64) -> Vec<(f64, f64)> {
    // last point per ball at or before t, then extrapolate along the segment to the next point
    let mut out = Vec::new();
    for i in 0..n_balls {
        let pts: Vec<&(f64, u32, f64, f64)> = trace.points.iter().filter(|p| p.1 == i).collect();
        if pts.is_empty() || pts[0].0 > t || pts[pts.len() - 1].0 < t {
            continue;
        }
        for w in pts.windows(2) {
            let (a, b) = (w[0], w[1]);
            if a.0 <= t && t <= b.0 {
                let f = if b.0 > a.0 { (t - a.0) / (b.0 - a.0) } else { 0.0 };
                let x = a.2 + (b.2 - a.2) * f;
                let y = a.3 + (b.3 - a.3) * f;
                if y < g.launch_y - 1.0 {
                    out.push((x, y));
                }
                break;
            }
        }
    }
    out
}
