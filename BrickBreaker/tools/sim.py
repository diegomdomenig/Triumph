"""Reference physics prototype used to calibrate against recordings (the Rust engine mirrors it).

Coordinates: full-resolution screen pixels, y down. Time unit: 60 Hz frames.
"""
import math
from dataclasses import dataclass, field

W = 1179.0                          # native iPhone width; the recording pads to 1180
CELL = W / 7                        # 168.43
INSET = (CELL - 160.0) / 2          # 4.21: drawn block = cell inset on every side
GRID_Y0 = 479.5 - INSET             # so that row-0 blocks start at y = 479.5
R = 24.0                            # drawn ball radius
LAUNCH_Y = 1962.3                   # resting / launch centre height
EPS = 1e-7


@dataclass
class Params:
    speed: float = 35.12            # px per frame
    interval: float = 6.0           # frames between launches
    ceiling: float = 480.5          # y of the top wall (ball centre bounces at ceiling + radius)
    radius: float = 24.75           # effective collision radius (Box2D-style skin makes it > 24)
    left: float = 0.0
    right: float = W
    round_corners: bool = True
    floor_y: float = 1966.0         # a falling ball lands when its centre reaches this y (then rests at LAUNCH_Y)
    tick: float = 0.0               # >0: quantise landing to this tick (frames); 0 = continuous (fits best)
    corner_noise_deg: float = 0.0   # std-dev of random rotation applied to corner-hit normals
    radius_noise: float = 0.0       # unused placeholder
    block_size: float = 160.0


def block_rect(r, c, p: Params):
    inset = (CELL - p.block_size) / 2
    x0 = c * CELL + inset
    y0 = GRID_Y0 + r * CELL + inset
    return x0, y0, x0 + p.block_size, y0 + p.block_size


def _ray_box(px, py, dx, dy, x0, y0, x1, y1):
    """Entry time of ray into an axis-aligned box (slab method) and the entry face normal."""
    tmin, tmax, n = -math.inf, math.inf, None
    for p, d, lo, hi, axis in ((px, dx, x0, x1, 0), (py, dy, y0, y1, 1)):
        if abs(d) < 1e-12:
            if p <= lo or p >= hi:
                return None
            continue
        t1, t2 = (lo - p) / d, (hi - p) / d
        nn = (-1.0, 0.0) if axis == 0 else (0.0, -1.0)
        if t1 > t2:
            t1, t2 = t2, t1
            nn = (1.0, 0.0) if axis == 0 else (0.0, 1.0)
        if t1 > tmin:
            tmin, n = t1, nn
        tmax = min(tmax, t2)
    if tmin > tmax or tmin < -EPS or n is None:
        return None
    return tmin, n


def _ray_circle(px, py, dx, dy, cx, cy, rad):
    fx, fy = px - cx, py - cy
    b = fx * dx + fy * dy
    c = fx * fx + fy * fy - rad * rad
    disc = b * b - c
    if disc < 0 or b >= 0:
        return None
    t = -b - math.sqrt(disc)
    if t < -EPS:
        return None
    hx, hy = px + t * dx - cx, py + t * dy - cy
    return t, (hx / rad, hy / rad)


def ray_block(px, py, dx, dy, rect, rad, round_corners):
    x0, y0, x1, y1 = rect
    if not round_corners:
        return _ray_box(px, py, dx, dy, x0 - rad, y0 - rad, x1 + rad, y1 + rad)
    best = None
    for box in ((x0 - rad, y0, x1 + rad, y1), (x0, y0 - rad, x1, y1 + rad)):
        h = _ray_box(px, py, dx, dy, *box)
        if h and (best is None or h[0] < best[0]):
            best = h
    for cx, cy in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
        h = _ray_circle(px, py, dx, dy, cx, cy, rad)
        if h and (best is None or h[0] < best[0]):
            best = h
    return best


@dataclass
class Ball:
    x: float
    y: float
    dx: float
    dy: float
    launched: bool = False
    landed: bool = False


@dataclass
class Result:
    damage: int
    blocks: dict
    first_land_x: float
    frames: list = field(default_factory=list)    # per frame: list of (x, y) of balls in flight
    hits: list = field(default_factory=list)      # (frame, ball, (r, c))


def simulate(blocks, launch_x, n_balls, angle_deg, p: Params = Params(), record=False, max_frames=20000, t_offset=0.0, rng=None):
    """Fire n_balls from launch_x at angle_deg (0 = right, 90 = up). Returns Result."""
    blocks = dict(blocks)
    rects = {k: block_rect(k[0], k[1], p) for k in blocks}
    a = math.radians(angle_deg)
    ux, uy = math.cos(a), -math.sin(a)
    balls = [Ball(launch_x, LAUNCH_Y, ux, uy) for _ in range(n_balls)]
    rad = p.radius
    damage = 0
    first_land = None
    first_land_t = math.inf
    res = Result(0, {}, None)
    frame = 0
    while frame < max_frames:
        frame += 1
        active = False
        for i, b in enumerate(balls):
            if b.landed:
                continue
            # ball i leaves at time i*interval; move only the part of this frame after launch
            t_start = max(frame - 1.0, t_offset + i * p.interval)
            if t_start >= frame:
                active = True
                continue
            b.launched = True
            dist = (frame - t_start) * p.speed
            guard = 0
            while dist > EPS and guard < 64:
                guard += 1
                best_t, best_n, best_k = dist, None, None
                # walls
                if b.dx < 0:
                    t = (p.left + rad - b.x) / b.dx
                    if -EPS <= t < best_t:
                        best_t, best_n, best_k = t, (1.0, 0.0), "wall"
                elif b.dx > 0:
                    t = (p.right - rad - b.x) / b.dx
                    if -EPS <= t < best_t:
                        best_t, best_n, best_k = t, (-1.0, 0.0), "wall"
                if b.dy < 0:
                    t = (p.ceiling + rad - b.y) / b.dy
                    if -EPS <= t < best_t:
                        best_t, best_n, best_k = t, (0.0, 1.0), "wall"
                elif b.dy > 0:
                    t = (p.floor_y - b.y) / b.dy
                    if -EPS <= t < best_t:
                        best_t, best_n, best_k = t, None, "floor"
                for k, rect in rects.items():
                    h = ray_block(b.x, b.y, b.dx, b.dy, rect, rad, p.round_corners)
                    if h and h[0] < best_t:
                        nx, ny = h[1]
                        if b.dx * nx + b.dy * ny < 0:
                            best_t, best_n, best_k = h[0], h[1], k
                t = max(best_t, 0.0)
                b.x += b.dx * t
                b.y += b.dy * t
                dist -= t
                if best_k is None:
                    break
                if best_k == "floor":
                    b.landed = True
                    # the engine notices the landing on its 120 Hz tick grid (launches sit on it)
                    now = frame - dist / p.speed
                    if p.tick > 0:
                        tick = t_offset + math.ceil((now - t_offset) / p.tick - 1e-9) * p.tick
                    else:
                        tick = now
                    lx = b.x + b.dx * (tick - now) * p.speed
                    if first_land is None or tick < first_land_t - 1e-9:
                        first_land, first_land_t = lx, tick
                    break
                nx, ny = best_n
                if rng is not None and p.corner_noise_deg > 0 and abs(nx) > 1e-9 and abs(ny) > 1e-9:
                    th = math.radians(rng.gauss(0.0, p.corner_noise_deg))
                    nx, ny = nx * math.cos(th) - ny * math.sin(th), nx * math.sin(th) + ny * math.cos(th)
                dot = b.dx * nx + b.dy * ny
                b.dx -= 2 * dot * nx
                b.dy -= 2 * dot * ny
                if best_k != "wall":
                    blocks[best_k] -= 1
                    damage += 1
                    if record:
                        res.hits.append((frame, i, best_k))
                    if blocks[best_k] <= 0:
                        del blocks[best_k]
                        del rects[best_k]
            if not b.landed:
                active = True
        if record:
            res.frames.append([(b.x, b.y) for b in balls if b.launched and not b.landed])
        if not active:
            break
    res.damage, res.blocks, res.first_land_x = damage, blocks, first_land
    return res
