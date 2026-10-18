"""Fast numpy bird's-eye images for image-MAPPO (no matplotlib in the loop).

Actor: ego-centric crop inside the sensing disk (heading = up).
Critic: full-arena map. Each robot and its personal-goal ray share an ID
so the centralized critic can see who is going where.

Channels (uint8, 0-255), both views:
  0  landmarks
  1  robots (same ID intensity as that robot's goal ray)
  2  personal-goal markers / robot→goal lines
  3  uncertainty (filled disk scaled by cov trace) + sense-ring (actor only)
"""
from __future__ import annotations

import numpy as np
from numba import njit

ACTOR_CH = 4
CRITIC_CH = 4
MAX_ID = 12  # identity scale; stable across curriculum N=3..12

# Arena that covers conic / two-cluster / spread layouts
DEFAULT_WORLD = (-620.0, 1180.0, -780.0, 780.0)  # xmin, xmax, ymin, ymax


@njit(cache=True)
def _clip_int(v, lo, hi):
    return int(max(lo, min(hi, v)))


@njit(cache=True)
def _draw_disk(ch, y, x, radius, val):
    h, w = ch.shape
    r = max(1, int(radius))
    yi, xi = int(round(y)), int(round(x))
    y0, y1 = max(0, yi - r), min(h, yi + r + 1)
    x0, x1 = max(0, xi - r), min(w, xi + r + 1)
    if y1 <= y0 or x1 <= x0:
        return
    v = np.uint8(val)
    r2 = r * r
    for py in range(y0, y1):
        for px in range(x0, x1):
            if (py - yi)**2 + (px - xi)**2 <= r2:
                if ch[py, px] < v:
                    ch[py, px] = v


@njit(cache=True)
def _draw_ring(ch, y, x, radius, val, thickness=1):
    h, w = ch.shape
    r = max(2, int(radius))
    t = max(1, int(thickness))
    yi, xi = int(round(y)), int(round(x))
    y0, y1 = max(0, yi - r - t), min(h, yi + r + t + 1)
    x0, x1 = max(0, xi - r - t), min(w, xi + r + t + 1)
    if y1 <= y0 or x1 <= x0:
        return
    v = np.uint8(val)
    r_out2 = (r + t)**2
    r_in2 = max(0, r - t)**2
    for py in range(y0, y1):
        for px in range(x0, x1):
            d2 = (py - yi)**2 + (px - xi)**2
            if r_in2 <= d2 <= r_out2:
                if ch[py, px] < v:
                    ch[py, px] = v


@njit(cache=True)
def _draw_line(ch, y0, x0, y1, x1, val):
    """Bresenham, silently skips out-of-bounds pixels."""
    h, w = ch.shape
    x0, y0, x1, y1 = int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    x, y = x0, y0
    n = 0
    limit = dx + abs(dy) + 3
    v = np.uint8(val)
    while n <= limit:
        if 0 <= x < w and 0 <= y < h:
            if ch[y, x] < v:
                ch[y, x] = v
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x += sx
        if e2 <= dx:
            err += dx
            y += sy
        n += 1


@njit(cache=True)
def _robot_id_u8(i: int) -> np.uint8:
    return np.uint8(int(round(255.0 * (i + 1) / float(MAX_ID))))


@njit(cache=True)
def _unc_u8(trace: float, max_uncertainty: float) -> np.uint8:
    return np.uint8(int(max(0.0, min(trace / max(max_uncertainty, 1e-6), 1.0)) * 255))


@njit(cache=True)
def _world_to_pix(xy, bounds, h, w):
    xmin, xmax, ymin, ymax = bounds
    px = (float(xy[0]) - xmin) / max(xmax - xmin, 1e-6) * (w - 1)
    py = (ymax - float(xy[1])) / max(ymax - ymin, 1e-6) * (h - 1)
    return py, px


def render_critic_image(
    sim,
    size: int = 96,
    world_bounds=DEFAULT_WORLD,
    max_uncertainty: float = 100.0,
) -> np.ndarray:
    """(C, H, W) uint8 map of the whole ground."""
    h = w = int(size)
    img = np.zeros((CRITIC_CH, h, w), dtype=np.uint8)
    if sim is None:
        return img

    pos = sim.get_pos(true=False)
    headings = sim.get_heading(true=False)
    n = int(sim.N)

    for lm in sim.landmarks:
        py, px = _world_to_pix(lm, world_bounds, h, w)
        _draw_disk(img[0], py, px, 1, 220)

    for i in range(n):
        rid = _robot_id_u8(i)
        py, px = _world_to_pix(pos[i], world_bounds, h, w)
        gy, gx = _world_to_pix(sim.final_goals[i], world_bounds, h, w)
        _draw_line(img[2], py, px, gy, gx, rid)
        _draw_disk(img[2], gy, gx, 2, rid)
        _draw_disk(img[1], py, px, 2, rid)
        # short heading tick
        tick = 18.0
        hx = pos[i][0] + tick * float(np.cos(headings[i]))
        hy = pos[i][1] + tick * float(np.sin(headings[i]))
        ty, tx = _world_to_pix((hx, hy), world_bounds, h, w)
        _draw_line(img[1], py, px, ty, tx, rid)
        tr = float(np.trace(sim.get_cov(i)))
        rad = 1 + int(round(8.0 * min(tr / max(max_uncertainty, 1.0), 1.0)))
        _draw_ring(img[3], py, px, rad, 220, 1)
        if sim.goal_reached[i]:
            _draw_ring(img[1], py, px, 4, 255, 1)
    return img


@njit(cache=True)
def _to_ego(xy, origin, c, s):
    """World → robot frame: +y forward (heading), +x right."""
    dx = float(xy[0]) - float(origin[0])
    dy = float(xy[1]) - float(origin[1])
    fwd = c * dx + s * dy
    right = -s * dx + c * dy
    return right, fwd


@njit(cache=True)
def _ego_to_pix(right, fwd, half_fov, h, w):
    px = (right + half_fov) / max(2.0 * half_fov, 1e-6) * (w - 1)
    py = (half_fov - fwd) / max(2.0 * half_fov, 1e-6) * (h - 1)
    # Clamp so distant objects (goals, landmarks) project onto the border
    px = max(2.0, min(float(w - 3.0), px))
    py = max(2.0, min(float(h - 3.0), py))
    return py, px


def render_actor_image(
    sim,
    robot_idx: int,
    size: int = 256,
    max_uncertainty: float = 100.0,
) -> np.ndarray:
    """(C, H, W) uint8 ego crop covering the whole arena but filtering distant neighbors."""
    h = w = int(size)
    img = np.zeros((ACTOR_CH, h, w), dtype=np.uint8)
    if sim is None:
        return img

    sense = float(getattr(sim, "sense_radius", 38.0))
    # Massive FOV so the entire arena is visible regardless of position/rotation
    # Focus FOV to 100 meters (sensing range is 38m)
    half_fov = 100.0
    pos = sim.get_pos(true=False)
    headings = sim.get_heading(true=False)
    origin = pos[robot_idx]
    theta = float(headings[robot_idx])
    c, s = float(np.cos(theta)), float(np.sin(theta))
    n = int(sim.N)
    cy, cx = 0.5 * (h - 1), 0.5 * (w - 1)

    # Sensing ring removed — it's a fixed constant that adds no information
    _draw_disk(img[1], cy, cx, 2, _robot_id_u8(robot_idx))
    _draw_line(img[1], cy, cx, cy - 6, cx, 255)  # heading = up (y decreases upwards)

    tr = float(np.trace(sim.get_cov(robot_idx)))
    rad = 2 + int(round(25.0 * min(tr / max(max_uncertainty, 1.0), 1.0)))
    _draw_ring(img[3], cy, cx, rad, 220, 2)

    # All landmarks are drawn (Global Map knowledge)
    for lm in sim.landmarks:
        right, fwd = _to_ego(lm, origin, c, s)
        py, px = _ego_to_pix(right, fwd, half_fov, h, w)
        _draw_disk(img[0], py, px, 2, 230)

    # Neighbors are ONLY drawn if within physical sense radius (Local Swarm knowledge)
    for j in range(n):
        if j == robot_idx:
            continue
        right, fwd = _to_ego(pos[j], origin, c, s)
        if np.hypot(right, fwd) > sense:
            continue
        py, px = _ego_to_pix(right, fwd, half_fov, h, w)
        _draw_disk(img[1], py, px, 2, _robot_id_u8(j))
        if sim.swarm_ids[j] is not None:
            _draw_ring(img[1], py, px, 3, 200, 1)
        trj = float(np.trace(sim.get_cov(j)))
        radj = 2 + int(round(25.0 * min(trj / max(max_uncertainty, 1.0), 1.0)))
        _draw_ring(img[3], py, px, radj, 220, 2)

        # Draw neighbor's goal direction (slightly dimmer to distinguish from own goal)
        ngoal = sim.final_goals[j]
        ngr, ngf = _to_ego(ngoal, origin, c, s)
        npy, npx = _ego_to_pix(ngr, ngf, half_fov, h, w)
        _draw_line(img[2], py, px, npy, npx, 150)
        _draw_disk(img[2], npy, npx, 3, 150)

    # Personal goal
    goal = sim.final_goals[robot_idx]
    gr, gf = _to_ego(goal, origin, c, s)
    py, px = _ego_to_pix(gr, gf, half_fov, h, w)
    _draw_line(img[2], cy, cx, py, px, 255)
    _draw_disk(img[2], py, px, 3, 255)

    return img


def image_to_rgb(img: np.ndarray) -> np.ndarray:
    """Preview helper: landmarks=green, robots=red, goals=blue."""
    ch, h, w = img.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :, 1] = img[0]
    rgb[:, :, 0] = img[1]
    rgb[:, :, 2] = img[2]
    if ch > 3:
        glow = img[3]
        rgb[:, :, 0] = np.maximum(rgb[:, :, 0], (glow * 0.35).astype(np.uint8))
        rgb[:, :, 1] = np.maximum(rgb[:, :, 1], (glow * 0.35).astype(np.uint8))
    return rgb
