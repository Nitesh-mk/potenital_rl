"""Exact Cartesian potential-game controller (user-provided reference).

Formation / collision / goal forces in the plane, then unicycle yaw rate from
dU/dtheta. Swarm join/leave by cosine alignment + sensing radius. Threat
(DMC) hull evasion included; pass an empty threat list to disable.
"""
from __future__ import annotations

import numpy as np

# --- Exact reference parameters ----------------------------------------------
V_cmd = 1.2
w_max = np.radians(25)  # unused by omega clip in reference; kept for fidelity
dt_ref = 0.1

w_goal = 2.5
w_info = 1.5
w_coll = 1.0
w_threat = 5.0
eta = 0.5  # unused by reference omega; eta_agile=1.0 is used instead

r_star = 8.0
d_min = 3.0
R_threat = 20.0

gamma_join = 0.95
gamma_stay = 0.70
R_sense = 15.0

# Hardcoded in reference compute_gradient_ascent:
eta_agile = 1.0
w_max_agile = 1.0


# --- Convex hull / threat utilities (verbatim) -------------------------------
def get_convex_hull(points):
    if len(points) <= 1:
        return points
    unique = []
    seen = set()
    for p in points:
        key = (float(p[0]), float(p[1]))
        if key not in seen:
            seen.add(key)
            unique.append(np.asarray(p, dtype=float))
    if len(unique) <= 2:
        return unique

    pts = sorted(unique, key=lambda x: (x[0], x[1]))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)

    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)

    return lower[:-1] + upper[:-1]


def dist_to_segment_squared(p, v, w):
    l2 = np.sum((w - v) ** 2)
    if l2 == 0:
        return np.sum((p - v) ** 2), v
    t = np.dot(p - v, w - v) / l2
    t = max(0, min(1, t))
    closest = v + t * (w - v)
    return np.sum((p - closest) ** 2), closest


def is_point_in_convex_polygon(p, hull):
    if len(hull) < 3:
        return False
    for i in range(len(hull)):
        v = hull[i]
        w = hull[(i + 1) % len(hull)]
        cross_prod = ((w[0] - v[0]) * (p[1] - v[1])
                      - (w[1] - v[1]) * (p[0] - v[0]))
        if cross_prod <= 0:
            return False
    return True


def update_threat_hulls(threats, R_threat_=R_threat):
    if not threats:
        return []
    adj = [[] for _ in range(len(threats))]
    for i in range(len(threats)):
        for j in range(i + 1, len(threats)):
            if np.linalg.norm(threats[i] - threats[j]) <= 2 * R_threat_:
                adj[i].append(j)
                adj[j].append(i)
    visited = [False] * len(threats)
    components = []
    for i in range(len(threats)):
        if not visited[i]:
            comp = []
            q = [i]
            visited[i] = True
            while q:
                curr = q.pop(0)
                comp.append(threats[curr])
                for n in adj[curr]:
                    if not visited[n]:
                        visited[n] = True
                        q.append(n)
            components.append(comp)
    return [get_convex_hull(comp) for comp in components]


def compute_omega(pos, theta, swarm_mean_goal, neighbor_pos, neighbor_same_swarm,
                  threat_hulls, R_sense_=R_sense):
    """Exact Agent.compute_gradient_ascent → omega."""
    diff_goal = swarm_mean_goal - pos
    d_goal = np.linalg.norm(diff_goal)
    g_hat = diff_goal / d_goal if d_goal > 1e-4 else np.zeros(2)

    f_info = np.zeros(2)
    f_coll = np.zeros(2)
    f_threat = np.zeros(2)

    for npos, same in zip(neighbor_pos, neighbor_same_swarm):
        if not same:
            continue
        diff = pos - npos
        d_ij = np.linalg.norm(diff)
        if d_ij == 0 or d_ij > R_sense_:
            continue
        n_ij = diff / d_ij
        f_info += -2 * w_info * (d_ij - r_star) * n_ij
        if d_ij < d_min:
            f_coll += 2 * w_coll * (d_min - d_ij) * n_ij

    for hull in threat_hulls:
        closest_pt = None
        min_dist_sq = float("inf")
        is_inside = False
        if len(hull) == 1:
            closest_pt = hull[0]
            min_dist_sq = np.sum((pos - closest_pt) ** 2)
        elif len(hull) == 2:
            min_dist_sq, closest_pt = dist_to_segment_squared(pos, hull[0], hull[1])
        else:
            is_inside = is_point_in_convex_polygon(pos, hull)
            for i in range(len(hull)):
                dist_sq, pt = dist_to_segment_squared(
                    pos, hull[i], hull[(i + 1) % len(hull)])
                if dist_sq < min_dist_sq:
                    min_dist_sq = dist_sq
                    closest_pt = pt

        d_it = np.sqrt(min_dist_sq)
        if is_inside:
            d_it = -d_it

        sense_margin = 15.0
        if d_it < R_threat + sense_margin:
            diff_t = pos - closest_pt
            len_t = np.linalg.norm(diff_t)
            if len_t > 1e-6:
                n_it = diff_t / len_t
                if is_inside:
                    n_it = -n_it
            else:
                n_it = np.array([1.0, 0.0])

            dist_to_boundary = d_it - R_threat
            if dist_to_boundary > 0:
                mag = w_threat * (1.0 / dist_to_boundary - 1.0 / sense_margin)
            else:
                mag = w_threat * (1.0 / 0.1 - 1.0 / sense_margin)

            cross = n_it[0] * g_hat[1] - n_it[1] * g_hat[0]
            sign = 1 if cross >= 0 else -1
            t_it = np.array([-n_it[1] * sign, n_it[0] * sign])
            f_threat += mag * (n_it + 1.2 * t_it)

    net_gradient = (w_goal * g_hat) + f_info + f_coll + f_threat
    vx = np.cos(theta)
    vy = np.sin(theta)
    dU_dTheta = -net_gradient[0] * vy + net_gradient[1] * vx
    omega = eta_agile * dU_dTheta
    return float(np.clip(omega, -w_max_agile, w_max_agile))


def speed_command(pos, final_goal, at_final_waypoint, v_cmd=V_cmd):
    """Exact Agent.step speed schedule."""
    dist_to_final = np.linalg.norm(final_goal - pos)
    v = v_cmd
    if dist_to_final < 5.0 and at_final_waypoint:
        v = v_cmd * (dist_to_final / 5.0)
    if dist_to_final < 0.1 and at_final_waypoint:
        v = 0.0
    return float(v)


def manage_swarms_cartesian(positions, individual_goals, swarm_ids, cooldowns,
                            R_sense_=R_sense, gamma_join_=gamma_join,
                            gamma_stay_=gamma_stay):
    """
    Exact manage_swarms, adapted to list/array state.

    swarm_ids[i] is None for solo (mapped from reference's swarm_id == agent id).
    Returns updated swarm_ids (logical labels: None or shared int), cooldowns,
    and swarm_mean_goals dict keyed by logical sid (None means use own goal).
    """
    N = len(positions)
    # Working copy using "solo id = i" like the reference, then map back.
    sid = []
    for i in range(N):
        if swarm_ids[i] is None:
            sid.append(i)  # solo → own id
        else:
            sid.append(int(swarm_ids[i]))
    cd = list(cooldowns)

    swarms = {}
    for i in range(N):
        swarms.setdefault(sid[i], []).append(i)

    swarm_mean_goals = {}
    for s_id, members in swarms.items():
        swarm_mean_goals[s_id] = np.mean(
            [individual_goals[m] for m in members], axis=0)

    for i in range(N):
        if cd[i] > 0:
            cd[i] -= 1
            continue

        my_g_dir = individual_goals[i] - positions[i]
        norm = np.linalg.norm(my_g_dir)
        my_g_hat = my_g_dir / norm if norm > 0 else np.zeros(2)

        in_group = len(swarms[sid[i]]) > 1

        if in_group:
            s_mean = swarm_mean_goals[sid[i]]
            s_dir = s_mean - positions[i]
            s_hat = (s_dir / np.linalg.norm(s_dir)
                     if np.linalg.norm(s_dir) > 0 else np.zeros(2))
            alignment = float(np.dot(my_g_hat, s_hat))
            if alignment < gamma_stay_:
                sid[i] = i
                cd[i] = 30
                swarms[sid[i]] = [i]
                swarm_mean_goals[sid[i]] = individual_goals[i]
        else:
            best_swarm = None
            best_align = gamma_join_
            for s_id, members in swarms.items():
                if s_id == sid[i]:
                    continue
                dist_to_swarm = float(np.mean([
                    np.linalg.norm(positions[i] - positions[m]) for m in members]))
                if dist_to_swarm > R_sense_:
                    continue
                s_mean = swarm_mean_goals[s_id]
                s_dir = s_mean - positions[i]
                s_hat = (s_dir / np.linalg.norm(s_dir)
                         if np.linalg.norm(s_dir) > 0 else np.zeros(2))
                alignment = float(np.dot(my_g_hat, s_hat))
                if alignment > best_align:
                    best_align = alignment
                    best_swarm = s_id
            if best_swarm is not None:
                sid[i] = best_swarm
                cd[i] = 30

    # Rebuild groups after updates (reference updates locally; recompute means)
    swarms = {}
    for i in range(N):
        swarms.setdefault(sid[i], []).append(i)
    swarm_mean_goals = {}
    for s_id, members in swarms.items():
        swarm_mean_goals[s_id] = np.mean(
            [individual_goals[m] for m in members], axis=0)

    # Map back: solo (sid==i and alone) → None; groups → min(member) as label
    out_ids = [None] * N
    mean_by_robot = [None] * N
    for s_id, members in swarms.items():
        if len(members) == 1 and sid[members[0]] == members[0]:
            out_ids[members[0]] = None
            mean_by_robot[members[0]] = individual_goals[members[0]]
        else:
            label = int(min(members))  # stable positive label
            for m in members:
                out_ids[m] = label
                mean_by_robot[m] = swarm_mean_goals[s_id]

    return out_ids, cd, mean_by_robot
