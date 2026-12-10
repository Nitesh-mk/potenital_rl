"""Two-stream actor image + landmark-aware critic image for hybrid MAPPO.

ACTOR  (4, H, W) -- two streams stacked on the channel axis
  Stream A (world frame, whole arena)   "where am I going"
    ch0  landmarks
    ch1  own position + own goal marker + ray to it
  Stream B (ego frame, heading-up, FOV = 2 * sense_radius)  "who is around me"
    ch2  neighbor disks AND their goal-heading rays, plus my own goal ray.
         Three distinct intensities, so one channel carries both position and
         goal bearing. Alignment is then just the angle between rays, which
         also preserves left/right -- a cosine cannot, since cos(+90)=cos(-90).
    ch3  2-sigma covariance ellipses (self + neighbors)

CRITIC (3, H, W) -- whole arena, world frame
    ch0  landmarks          <- the variable the 120-D vector state is missing
    ch1  robots + rays to their goals
    ch2  2-sigma covariance ellipses, magnified to be resolvable

No current-heading tick anywhere: the ego crop is already rotated heading-up,
so "up" is the heading, and the world stream only cares about the goal bearing.

Robot identity is deliberately NOT encoded as pixel intensity: index-based IDs
are not permutation invariant. Exact per-robot values reach the critic through
the vector half of the hybrid observation instead.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from swarm_image_obs import (
    DEFAULT_WORLD,
    _draw_disk,
    _draw_line,
    _to_ego,
    _world_to_pix,
)

ACTOR_CH_V2 = 4
CRITIC_CH_V2 = 3

# Which entries of the env's 10-D _get_vec_obs the actor still needs. The rest
# (unc, goal_align, nbr_align, goal_vs_nbr, swarm_mean_align) are now visible
# in the images; feeding them as scalars too would let gradient descent take
# the short MLP path and leave the CNN untrained.
#   1 goal_dist   global distance, which convnets measure poorly
#   5 in_swarm    a latch; no pixels encode it
#   7 frames_norm elapsed time; a single frame cannot show duration
#   8 n_nbrs_norm countable in principle, but CNNs count badly
#   9 progress    needs _initial_dist from reset, i.e. episode memory
ACTOR_VEC_IDX_V2 = (1, 5, 7, 8, 9)
VEC_ACTOR_V2 = len(ACTOR_VEC_IDX_V2)
ACTOR_VEC_NAMES_V2 = ("goal_dist", "in_swarm", "frames_norm",
                      "n_nbrs_norm", "progress")

# Named selections of the env's 10-D local vector for the actor. "v2" is the
# trimmed set above. Measurement showed the actor's only covariance channel
# under "v2" is a 2-6 px ellipse, and covariance is the quantity the policy
# is supposed to trade goal progress against, so "v2unc" restores it as a
# scalar and "full" additionally hands over the alignment features the
# heuristic gates on, so RL does not have to re-derive them from ray pixels.
ALL_VEC_NAMES = ("unc", "goal_dist", "goal_align", "nbr_align", "goal_vs_nbr",
                 "in_swarm", "swarm_mean_align", "frames_norm", "n_nbrs_norm",
                 "progress", "t_norm", "arrived")
ACTOR_VEC_PRESETS = {
    "v2": ACTOR_VEC_IDX_V2,
    "v2unc": (0, 1, 5, 7, 8, 9),
    "full": tuple(range(12)),
}


def actor_vec_idx(preset: str):
    try:
        return ACTOR_VEC_PRESETS[str(preset)]
    except KeyError:
        raise ValueError(f"unknown actor_vec preset {preset!r}; "
                         f"choose from {sorted(ACTOR_VEC_PRESETS)}")


def actor_vec_preset_for_dim(dim: int) -> str:
    """Recover the preset from a checkpoint's input width (dims are unique)."""
    for name, idx in ACTOR_VEC_PRESETS.items():
        if len(idx) == int(dim):
            return name
    raise ValueError(f"no actor_vec preset has {dim} inputs")

COV_SIGMA = 2.0        # draw the 2-sigma contour

# Ellipse magnification is derived from max_uncertainty rather than fixed, so
# changing dt (which changes how fast covariance grows) cannot silently turn a
# channel into a solid blob. A robot sitting exactly at max_uncertainty draws
# an ellipse of radius `target_m`; everything else scales from there.
_EGO_TARGET_FRAC = 0.40    # of the ego FOV radius (= sense_radius)
_WORLD_TARGET_FRAC = 0.05  # of the arena width


def _auto_mag(max_uncertainty: float, target_m: float) -> float:
    sigma_ref = np.sqrt(max(float(max_uncertainty), 1e-6) / 2.0)
    return float(target_m / max(COV_SIGMA * sigma_ref, 1e-6))

# Stream B ch2 intensity legend. Disks are brightest so that a ray crossing a
# neighbour never erases it under max-blending.
_V_NBR_DISK = 255
_V_NBR_RAY = 150
_V_OWN_RAY = 90

# Length of the goal-heading rays, as a fraction of the ego FOV radius.
_HEADING_FRAC = 0.35


@njit(cache=True)
def _draw_ellipse_quad(ch, cy, cx, sx, sy, a11, a12, a22, val, max_r_px):
    """Fill {d : d^T A d <= 1}, d = offset in metres in the frame A is given in.

    sx, sy are px per metre along image x and y. Pixel (py, px) maps back to
    metres as d0 = (px - cx) / sx, d1 = -(py - cy) / sy (image y grows down).
    """
    h, w = ch.shape
    r = max(1, int(max_r_px) + 1)
    yi, xi = int(round(cy)), int(round(cx))
    y0, y1 = max(0, yi - r), min(h, yi + r + 1)
    x0, x1 = max(0, xi - r), min(w, xi + r + 1)
    if y1 <= y0 or x1 <= x0:
        return
    v = np.uint8(val)
    ix, iy = 1.0 / max(sx, 1e-9), 1.0 / max(sy, 1e-9)
    for py in range(y0, y1):
        d1 = -(py - cy) * iy
        for px in range(x0, x1):
            d0 = (px - cx) * ix
            q = a11 * d0 * d0 + 2.0 * a12 * d0 * d1 + a22 * d1 * d1
            if q <= 1.0:
                if ch[py, px] < v:
                    ch[py, px] = v


def _cov_quadform(P, mag, R=None):
    """Quadratic-form matrix of the magnified k-sigma ellipse, and its largest
    semi-axis in metres. R (2x2) optionally rotates the world covariance into
    another frame."""
    P = np.asarray(P, dtype=np.float64)[:2, :2]
    if R is not None:
        P = R @ P @ R.T
    P = P + np.eye(2) * 1e-6
    k2 = (COV_SIGMA * mag) ** 2
    A = np.linalg.inv(k2 * P)
    lam = np.linalg.eigvalsh(P)
    semi = float(COV_SIGMA * mag * np.sqrt(max(lam[-1], 1e-9)))
    return A, semi


def _goal_dir(sim, i, pos):
    d = sim.final_goals[i] - pos[i]
    n = np.linalg.norm(d)
    return d / n if n > 1e-6 else np.array([1.0, 0.0])


def render_actor_image_v2(
    sim,
    robot_idx: int,
    size: int = 64,
    world_bounds=DEFAULT_WORLD,
    max_uncertainty: float = 100.0,
) -> np.ndarray:
    h = w = int(size)
    img = np.zeros((ACTOR_CH_V2, h, w), dtype=np.uint8)
    if sim is None:
        return img

    pos = sim.get_pos(true=False)
    headings = sim.get_heading(true=False)
    origin = pos[robot_idx]
    theta = float(headings[robot_idx])
    c, s = float(np.cos(theta)), float(np.sin(theta))
    n = int(sim.N)
    # world -> ego rotation, matching _to_ego: [right, fwd] = M @ [dx, dy]
    M = np.array([[-s, c], [c, s]], dtype=np.float64)

    # ---------------- Stream A: world frame, whole arena ----------------
    for lm in sim.landmarks:
        py, px = _world_to_pix(lm, world_bounds, h, w)
        _draw_disk(img[0], py, px, 1, 230)

    ay, ax = _world_to_pix(origin, world_bounds, h, w)
    gy, gx = _world_to_pix(sim.final_goals[robot_idx], world_bounds, h, w)
    _draw_line(img[1], ay, ax, gy, gx, 120)
    _draw_disk(img[1], gy, gx, 2, 180)
    _draw_disk(img[1], ay, ax, 2, 255)

    # ---------------- Stream B: ego frame, heading-up -------------------
    sense = float(getattr(sim, "sense_radius", 38.0))
    scale = (w - 1) / (2.0 * sense)          # px per metre
    cy, cx = 0.5 * (h - 1), 0.5 * (w - 1)
    ray_px = _HEADING_FRAC * sense * scale
    cov_mag = _auto_mag(max_uncertainty, _EGO_TARGET_FRAC * sense)
    my_dir = _goal_dir(sim, robot_idx, pos)

    # my own goal bearing from the centre, in the same frame as the neighbours'
    # so the network can read alignment off as an angle between two rays
    mr, mf = M @ my_dir
    _draw_line(img[2], cy, cx, cy - mf * ray_px, cx + mr * ray_px, _V_OWN_RAY)

    A, semi = _cov_quadform(sim.get_cov(robot_idx), cov_mag, R=M)
    _draw_ellipse_quad(img[3], cy, cx, scale, scale,
                       A[0, 0], A[0, 1], A[1, 1], 255, semi * scale)

    for j in range(n):
        if j == robot_idx:
            continue
        right, fwd = _to_ego(pos[j], origin, c, s)
        if np.hypot(right, fwd) > sense:
            continue                          # out of FOV: drop, never clamp
        py, px = cy - fwd * scale, cx + right * scale
        if not (0 <= py < h and 0 <= px < w):
            continue

        jr, jf = M @ _goal_dir(sim, j, pos)
        _draw_line(img[2], py, px, py - jf * ray_px, px + jr * ray_px,
                   _V_NBR_RAY)
        _draw_disk(img[2], py, px, 2, _V_NBR_DISK)

        Aj, semij = _cov_quadform(sim.get_cov(j), cov_mag, R=M)
        _draw_ellipse_quad(img[3], py, px, scale, scale,
                           Aj[0, 0], Aj[0, 1], Aj[1, 1], 160, semij * scale)

    return img


def render_critic_image_v2(
    sim,
    size: int = 128,
    world_bounds=DEFAULT_WORLD,
    max_uncertainty: float = 100.0,
) -> np.ndarray:
    h = w = int(size)
    img = np.zeros((CRITIC_CH_V2, h, w), dtype=np.uint8)
    if sim is None:
        return img

    xmin, xmax, ymin, ymax = world_bounds
    sx = (w - 1) / max(xmax - xmin, 1e-6)
    sy = (h - 1) / max(ymax - ymin, 1e-6)
    cov_mag = _auto_mag(max_uncertainty, _WORLD_TARGET_FRAC * (xmax - xmin))

    for lm in sim.landmarks:
        py, px = _world_to_pix(lm, world_bounds, h, w)
        _draw_disk(img[0], py, px, 1, 230)

    pos = sim.get_pos(true=False)
    for i in range(int(sim.N)):
        py, px = _world_to_pix(pos[i], world_bounds, h, w)
        gy, gx = _world_to_pix(sim.final_goals[i], world_bounds, h, w)
        _draw_line(img[1], py, px, gy, gx, 110)
        _draw_disk(img[1], gy, gx, 1, 180)
        _draw_disk(img[1], py, px, 2, 255)
        A, semi = _cov_quadform(sim.get_cov(i), cov_mag)
        _draw_ellipse_quad(img[2], py, px, sx, sy,
                           A[0, 0], A[0, 1], A[1, 1], 200, semi * max(sx, sy))
    return img


ACTOR_NAMES_V2 = (
    "A.ch0  landmarks (world)",
    "A.ch1  me + goal + ray to it (world)",
    "B.ch2  neighbors + their goal headings (ego)",
    "B.ch3  2-sigma cov ellipses (ego)",
)
CRITIC_NAMES_V2 = (
    "ch0  landmarks (was missing entirely)",
    "ch1  all robots + goal rays",
    "ch2  cov ellipses, auto-magnified",
)
