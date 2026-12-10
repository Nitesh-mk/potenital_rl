"""Interactive-sim potential-game controller (Python port of interactive_sim.html).

This is the steering law used by the browser demo, which is better damped than
the reference Cartesian controller:

  * goal term is a proportional heading error, so there is no unstable
    equilibrium at 180 deg and no mean-goal stickiness (each robot always
    steers to its *own* waypoint; cohesion comes from the info term alone),
  * formation terms fade out near the personal goal,
  * yaw rate is eta * dPhi/dtheta clipped to w_max,
  * speed uses a smoothstep deceleration into the final waypoint.

Threat (DMC) hull evasion mirrors the non-TEZ branch of the JS code.
"""
from __future__ import annotations

import numpy as np

from cartesian_potential_controller import (  # geometry helpers are identical
    get_convex_hull,
    dist_to_segment_squared,
    is_point_in_convex_polygon,
    update_threat_hulls,
)

# --- Reference parameters (interactive_sim.html `params`) --------------------
V_cmd = 1.2
w_max = np.radians(25)
dt_ref = 0.1

w_goal = 2.5
w_info = 1.5
w_coll = 1.0
w_threat = 5.0
eta = 0.5

r_star = 8.0
d_min = 3.0
R_threat = 20.0

gamma_join = 0.95
gamma_stay = 0.70
R_sense = 15.0

# Aliases so callers can tune this module with the same names as the reference
# controller (the JS law has no separate "agile" gains).
eta_agile = eta
w_max_agile = w_max

# TEZ (threat engagement zone): heading-dependent capture boundary instead of
# a plain circular keep-out. Mirrors the useTEZ branch of interactive_sim.html.
use_tez = False
r_safe = 2.0
mu = 0.5
eps_A = np.radians(40.0)
TEZ_DTH = 0.05            # finite-difference step for d(d_b)/dtheta

SENSE_MARGIN = 15.0
VORTEX_GAIN = 0.9
FADE_SCALE = 2.5          # formation fade starts at FADE_SCALE * r_star
DECEL_RADIUS = 8.0        # smoothstep braking distance to the final waypoint
STOP_RADIUS = 0.3
LOOKAHEAD = 1.0           # predicted step used by the formation gradient


def configure(**kwargs):
    """Set module-level gains.

    compute_omega reads these globals directly, so every caller that wants to
    tune the law -- dashboard, trainer, sweep -- has to come through here
    rather than passing arguments.
    """
    g = globals()
    for k, v in kwargs.items():
        if k not in g:
            raise KeyError(f"unknown interactive_pg parameter {k!r}")
        g[k] = v if isinstance(v, bool) else float(v)
    # eta/w_max are the interactive names; the reference law calls the same
    # two knobs eta_agile/w_max_agile and both are read in places.
    if "eta" in kwargs:
        g["eta_agile"] = g["eta"]
    if "w_max" in kwargs:
        g["w_max_agile"] = g["w_max"]


def snapshot():
    """Current gains, for logging."""
    keys = ("w_goal", "w_info", "w_coll", "w_threat", "r_star", "d_min",
            "eta", "w_max", "R_sense", "V_cmd", "gamma_join", "gamma_stay",
            "R_threat", "use_tez")
    return {k: globals()[k] for k in keys}


def _wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def tez_rho(xi, R=None, r=None, v_cmd=None, w_max_=None):
    """TEZ boundary radius at relative bearing xi (verbatim from the JS)."""
    R = R_threat if R is None else float(R)
    r = r_safe if r is None else float(r)
    v_cmd = V_cmd if v_cmd is None else float(v_cmd)
    w_max_ = w_max if w_max_ is None else float(w_max_)

    a_turn = v_cmd / max(w_max_, 1e-6)
    sign_xi = 1.0 if xi >= 0 else -1.0
    Dx = a_turn * np.sin(eps_A) + (mu * R - a_turn * eps_A) * np.cos(eps_A)
    Dy = (a_turn * (1.0 - np.cos(eps_A))
          + sign_xi * (mu * R - a_turn * eps_A) * np.sin(eps_A))

    mu_hat = np.hypot(Dx, Dy) / max(R, 1e-9)
    eps_hat = np.arctan2(Dy, Dx)

    abs_xi = abs(xi)
    term1 = np.cos(abs_xi + eps_hat)
    val2 = ((R + r) / max(mu_hat * R, 1e-9)) ** 2 - np.sin(abs_xi + eps_hat) ** 2
    term2 = np.sqrt(val2) if val2 > 0 else 0.0
    return float(mu_hat * R * (term1 + term2))


def tez_polygon(threat, theta, n=60, R=None, r=None, v_cmd=None, w_max_=None):
    """TEZ outline around `threat` for a robot heading `theta` (for plotting)."""
    T = np.asarray(threat, dtype=float)
    pts = []
    for i in range(n + 1):
        xi = -np.pi + (2.0 * np.pi * i) / n
        rho = tez_rho(xi, R, r, v_cmd, w_max_)
        phi = theta - xi - np.pi
        pts.append([float(T[0] + rho * np.cos(phi)), float(T[1] + rho * np.sin(phi))])
    return pts


def _tez_db(pos, theta, T, R=None, r=None, v_cmd=None, w_max_=None):
    """Signed distance to the TEZ boundary for a unit-lookahead pose."""
    px = pos[0] + np.cos(theta)
    py = pos[1] + np.sin(theta)
    dx, dy = px - T[0], py - T[1]
    dist = float(np.hypot(dx, dy))
    los = np.arctan2(-dy, -dx)
    xi = _wrap(theta - los)
    return dist - tez_rho(xi, R, r, v_cmd, w_max_)


def compute_omega(pos, theta, individual_goal, neighbor_pos,
                  neighbor_same_swarm, threat_hulls, final_goal=None,
                  R_sense_=None, lookahead=None, threats=None):
    """Port of Agent.computeGradientAscent (non-TEZ branch) -> omega."""
    R_sense_ = R_sense if R_sense_ is None else float(R_sense_)
    lookahead = LOOKAHEAD if lookahead is None else float(lookahead)
    pos = np.asarray(pos, dtype=float)
    individual_goal = np.asarray(individual_goal, dtype=float)
    if final_goal is None:
        final_goal = individual_goal
    final_goal = np.asarray(final_goal, dtype=float)

    cosT, sinT = np.cos(theta), np.sin(theta)
    p_pred = pos + lookahead * np.array([cosT, sinT])

    diff_goal = individual_goal - pos
    g_norm = float(np.linalg.norm(diff_goal))
    g_hat = diff_goal / g_norm if g_norm > 0.1 else np.zeros(2)

    # Goal term: proportional heading error (the stabilising difference).
    if g_norm > 0.1:
        d_phi = w_goal * _wrap(np.arctan2(g_hat[1], g_hat[0]) - theta)
    else:
        d_phi = 0.0

    # Formation terms fade as the robot closes on its own final waypoint.
    dist_final = float(np.linalg.norm(final_goal - pos))
    fade_start = FADE_SCALE * r_star
    info_fade = float(np.clip((dist_final - r_star) / max(fade_start - r_star, 1e-6),
                              0.0, 1.0))

    # Averaged over neighbours, not summed: the goal term is bounded by
    # w_goal * pi, so an un-averaged sum makes cohesion drown it out as the
    # swarm grows (~3x the goal term at 10 members) and omega rides the clip.
    # Averaging keeps w_info meaning the same thing at size 2 and size 12.
    pair_grad = 0.0
    n_nbr = 0
    for npos, same in zip(neighbor_pos, neighbor_same_swarm):
        if not same:
            continue
        delta = p_pred - np.asarray(npos, dtype=float)
        d_pred = float(np.linalg.norm(delta))
        if d_pred < 1e-6 or d_pred > R_sense_:
            continue
        n_nbr += 1
        dd_dtheta = (1.0 / d_pred) * (-delta[0] * sinT + delta[1] * cosT)
        pair_grad += -w_info * 2.0 * (d_pred - r_star) * dd_dtheta * info_fade
        if d_pred < d_min:
            pair_grad += w_coll * 2.0 * (d_min - d_pred) * dd_dtheta
    if n_nbr > 0:
        d_phi += pair_grad / n_nbr

    if use_tez:
        # Heading-dependent capture boundary; replaces the hull barrier.
        for T in (threats or []):
            T = np.asarray(T, dtype=float)
            db = _tez_db(pos, theta, T)
            if db >= SENSE_MARGIN:
                continue
            db_p = _tez_db(pos, theta + TEZ_DTH, T)
            db_m = _tez_db(pos, theta - TEZ_DTH, T)
            dd_dtheta = (db_p - db_m) / (2.0 * TEZ_DTH)

            if db > 0.1:
                mag = w_threat * (1.0 / db - 1.0 / SENSE_MARGIN)
            else:
                mag = w_threat * (1.0 / 0.1 - 1.0 / SENSE_MARGIN)

            d_phi += mag * dd_dtheta

            diff_t = p_pred - T
            len_t = float(np.linalg.norm(diff_t))
            if len_t > 1e-6:
                e = diff_t / len_t
                cross = e[0] * g_hat[1] - e[1] * g_hat[0]
                sign = 1.0 if cross >= 0 else -1.0
                d_phi += mag * VORTEX_GAIN * sign * (e[0] * cosT + e[1] * sinT)

        omega = eta * d_phi
        return float(np.clip(omega, -w_max, w_max))

    for hull in threat_hulls:
        hull = [np.asarray(h, dtype=float) for h in hull]
        closest_pt = None
        min_dist_sq = float("inf")
        is_inside = False
        if len(hull) == 1:
            closest_pt = hull[0]
            min_dist_sq = float(np.sum((p_pred - closest_pt) ** 2))
        elif len(hull) == 2:
            min_dist_sq, closest_pt = dist_to_segment_squared(p_pred, hull[0], hull[1])
        else:
            is_inside = is_point_in_convex_polygon(p_pred, hull)
            for k in range(len(hull)):
                dist_sq, pt = dist_to_segment_squared(
                    p_pred, hull[k], hull[(k + 1) % len(hull)])
                if dist_sq < min_dist_sq:
                    min_dist_sq = dist_sq
                    closest_pt = pt

        raw_dist = float(np.sqrt(min_dist_sq))
        if is_inside:
            raw_dist = -raw_dist
        dist_to_boundary = raw_dist - R_threat
        if dist_to_boundary >= SENSE_MARGIN:
            continue

        diff_t = p_pred - closest_pt
        len_t = float(np.linalg.norm(diff_t))
        if len_t > 1e-6:
            e = diff_t / len_t
            if is_inside:
                e = -e
        else:
            e = np.array([-cosT, -sinT])

        if dist_to_boundary > 0.1:
            mag = w_threat * (1.0 / dist_to_boundary - 1.0 / SENSE_MARGIN)
        else:
            mag = w_threat * (1.0 / 0.1 - 1.0 / SENSE_MARGIN)

        d_phi += mag * (-e[0] * sinT + e[1] * cosT)

        cross = e[0] * g_hat[1] - e[1] * g_hat[0]
        sign = 1.0 if cross >= 0 else -1.0
        d_phi += mag * VORTEX_GAIN * sign * (e[0] * cosT + e[1] * sinT)

    omega = eta * d_phi
    return float(np.clip(omega, -w_max, w_max))


def speed_command(pos, final_goal, at_final_waypoint, v_cmd=None,
                  decel_radius=None):
    """Port of Agent.step's smoothstep speed schedule."""
    v_cmd = V_cmd if v_cmd is None else float(v_cmd)
    decel_radius = DECEL_RADIUS if decel_radius is None else float(decel_radius)
    dist_final = float(np.linalg.norm(np.asarray(final_goal, dtype=float)
                                      - np.asarray(pos, dtype=float)))
    if not at_final_waypoint:
        return v_cmd
    if dist_final < STOP_RADIUS:
        return 0.0
    if dist_final < decel_radius:
        t = dist_final / decel_radius
        return v_cmd * t * t * (3.0 - 2.0 * t)
    return v_cmd


def manage_swarms_cartesian(positions, individual_goals, swarm_ids, cooldowns,
                            final_goals=None, R_sense_=None, gamma_join_=None,
                            gamma_stay_=None):
    """Port of manageSwarms(). Same signature style as the reference manager.

    swarm_ids[i] is None for solo; returns (new_ids, cooldowns, mean_goals).
    """
    R_sense_ = R_sense if R_sense_ is None else float(R_sense_)
    gamma_join_ = gamma_join if gamma_join_ is None else float(gamma_join_)
    gamma_stay_ = gamma_stay if gamma_stay_ is None else float(gamma_stay_)

    n = len(positions)
    positions = [np.asarray(p, dtype=float) for p in positions]
    individual_goals = [np.asarray(g, dtype=float) for g in individual_goals]
    if final_goals is None:
        final_goals = individual_goals
    final_goals = [np.asarray(g, dtype=float) for g in final_goals]
    cooldowns = list(cooldowns)

    # Reference labelling: solo id == own index.
    sid = [i if swarm_ids[i] is None else int(swarm_ids[i]) for i in range(n)]

    def groups():
        out = {}
        for i in range(n):
            out.setdefault(sid[i], []).append(i)
        return out

    def mean_goals(g):
        return {s: np.mean([individual_goals[m] for m in members], axis=0)
                for s, members in g.items()}

    g = groups()
    mg = mean_goals(g)

    for i in range(n):
        if cooldowns[i] > 0:
            cooldowns[i] -= 1
            continue

        # Force leave once close to the personal goal.
        if (float(np.linalg.norm(final_goals[i] - positions[i])) < 10.0
                and len(g.get(sid[i], [])) > 1):
            g[sid[i]] = [m for m in g[sid[i]] if m != i]
            sid[i] = i
            cooldowns[i] = 50
            g[i] = [i]
            mg[i] = individual_goals[i].copy()
            continue

        gd = individual_goals[i] - positions[i]
        gn = float(np.linalg.norm(gd))
        g_hat = gd / gn if gn > 0 else np.zeros(2)

        members = g.get(sid[i], [i])
        if len(members) > 1:
            sm = mg[sid[i]]
            sd = sm - positions[i]
            sn = float(np.linalg.norm(sd))
            s_hat = sd / sn if sn > 0 else np.zeros(2)
            has_neighbor = any(
                float(np.linalg.norm(positions[i] - positions[m])) <= R_sense_
                for m in members if m != i)
            if float(g_hat @ s_hat) < gamma_stay_ or not has_neighbor:
                g[sid[i]] = [m for m in g[sid[i]] if m != i]
                sid[i] = i
                cooldowns[i] = 30
                g[i] = [i]
                mg[i] = individual_goals[i].copy()
        else:
            best_swarm, best_align = None, gamma_join_
            for s, mem in g.items():
                if s == sid[i] or not mem:
                    continue
                has_neighbor = any(
                    float(np.linalg.norm(positions[i] - positions[m])) <= R_sense_
                    for m in mem)
                if not has_neighbor:
                    continue
                sd = mg[s] - positions[i]
                sn = float(np.linalg.norm(sd))
                s_hat = sd / sn if sn > 0 else np.zeros(2)
                align = float(g_hat @ s_hat)
                if align > best_align:
                    best_align, best_swarm = align, s
            if best_swarm is not None:
                g[sid[i]] = [m for m in g.get(sid[i], []) if m != i]
                sid[i] = best_swarm
                g[best_swarm].append(i)
                cooldowns[i] = 30

    g = groups()
    mg = mean_goals(g)
    new_ids = [None if len(g[sid[i]]) < 2 else int(sid[i]) for i in range(n)]
    mean_out = {s: mg[s] for s in g}
    return new_ids, cooldowns, mean_out
