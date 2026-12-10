"""Designed multi-depot map layouts (2026-11-18).

Used by swarm_pettingzoo_env through three layout modes:
  "hubs"            random hub maps: 4-6 hubs, every robot travels from one hub to another
  "depots"          random convoy maps: fork, merge, crossing depots, shallow crossing
  "scen:NAME|LM"    one named design, e.g. "scen:pentagon|ends" or "scen:cross4|uniform:900"

Every function returns (regions, landmarks) like the make_*_layout functions in
swarm_pettingzoo_env: regions = one (start box, goal box) per robot (DynamicSwarmRL assigns
robot i to region i), landmarks = list of xy points. A layout is a list of "depots":
(start xy, target xy, share of robots, goal fan half-width [m], start blob radius [m]) in a
frame centred on the arena; the whole layout is then rotated by a random angle.

Landmark layouts:
  "ends"       only within 300 m of a start or a goal, so the middle of the map has none
  "goals"      only within 300 m of a goal
  "oasis"      like "goals", plus the first depot and its road to the centre
  "uniform:S"  a jittered grid with spacing S metres over the whole map

Why these maps: see the project note claude/map_design_for_rl_advantage.md. A learned
join/leave policy gains most where robots travel alone and cross robots coming from elsewhere
(hub maps); convoy maps are the control, where the alignment heuristic is already right.
"""
import numpy as np

CEN = np.array([240.0, 0.0])      # arena centre used by the other layouts
H = 750.0                         # depot distance from the centre -> about 1.5 km trips
A = 260.0                         # lane offset of the pinwheel


def _pol(deg, r=H):
    t = np.radians(deg)
    return np.array([r * np.cos(t), r * np.sin(t)])


def named_spec(name):
    """Depots of a named design."""
    if name == "headon2":      # two convoys from opposite sides
        return [(_pol(0), _pol(180), 0.5, 350.0), (_pol(180), _pol(0), 0.5, 350.0)]
    if name == "star3":        # three convoys cross in the middle
        return [(_pol(a), -_pol(a), 1 / 3, 250.0) for a in (0, 120, 240)]
    if name == "cross4":       # four convoys cross in the middle
        return [(_pol(a), -_pol(a), 0.25, 250.0) for a in (0, 90, 180, 270)]
    if name == "pinwheel4":    # four lanes in a # pattern; every convoy meets two others
        return [(np.array([-H, -A]), np.array([H, -A]), 0.25, 120.0),
                (np.array([H, A]), np.array([-H, A]), 0.25, 120.0),
                (np.array([-A, -H]), np.array([-A, H]), 0.25, 120.0),
                (np.array([A, H]), np.array([A, -H]), 0.25, 120.0)]
    if name == "shallowx2":    # two convoys cross at about 50 degrees
        return [(np.array([-H, 350.0]), np.array([H, -350.0]), 0.5, 150.0),
                (np.array([-H, -350.0]), np.array([H, 350.0]), 0.5, 150.0)]
    if name == "fork1":        # one depot, two destinations 70 degrees apart
        s = np.array([-H, 0.0])
        return [(s, s + _pol(35, 1500.0), 0.5, 120.0), (s, s + _pol(-35, 1500.0), 0.5, 120.0)]
    if name == "merge3":       # three depots, one destination
        return [(_pol(a), _pol(0), 1 / 3, 300.0) for a in (140, 180, 220)]
    if name == "street6":      # two-way street of six groups
        east = [(np.array([x, -15.0]), np.array([x + 1500.0, -15.0]), 1 / 6, 120.0) for x in (-900.0, -600.0, -300.0)]
        west = [(np.array([x, 15.0]), np.array([x - 1500.0, 15.0]), 1 / 6, 120.0) for x in (900.0, 600.0, 300.0)]
        return [d for pair in zip(east, west) for d in pair]
    if name == "street20":     # two-way street, single robots 150 m apart
        east = [(np.array([-1350.0 + 150.0 * i, -15.0]), np.array([150.0 + 150.0 * i, -15.0]), 0.05, 25.0, 6.0) for i in range(10)]
        west = [(np.array([1350.0 - 150.0 * i, 15.0]), np.array([-150.0 - 150.0 * i, 15.0]), 0.05, 25.0, 6.0) for i in range(10)]
        return east + west
    if name == "plus20":       # two crossing two-way streets, single robots 270 m apart
        out = []
        for i in range(5):
            d = 1350.0 - 270.0 * i
            out += [(np.array([-d, -15.0]), np.array([-d + 1500.0, -15.0]), 0.05, 25.0, 6.0),
                    (np.array([d, 15.0]), np.array([d - 1500.0, 15.0]), 0.05, 25.0, 6.0),
                    (np.array([15.0, -d]), np.array([15.0, -d + 1500.0]), 0.05, 25.0, 6.0),
                    (np.array([-15.0, d]), np.array([-15.0, d - 1500.0]), 0.05, 25.0, 6.0)]
        return out
    if name in ("hubs4", "pentagon", "hex6"):   # regular hubs, one route per ordered hub pair
        k = {"hubs4": 4, "pentagon": 5, "hex6": 6}[name]
        hubs = [_pol(90 + 360.0 / k * j, 700.0) for j in range(k)]
        return [(hubs[a], hubs[b], 1.0, 25.0, 18.0) for a in range(k) for b in range(k) if a != b]
    raise KeyError(name)


def _fit_routes(rng, spec, n):
    """One-robot routes (hub designs): draw n of them, or put extra robots on random routes."""
    if len(spec) > n:
        return [spec[i] for i in sorted(rng.choice(len(spec), n, replace=False))]
    if len(spec) < n:
        extra = rng.choice(len(spec), n - len(spec), replace=(n - len(spec) > len(spec)))
        add = np.bincount(extra, minlength=len(spec))
        return [(d[0], d[1], 1.0 + add[i]) + tuple(d[3:]) for i, d in enumerate(spec)]
    return spec


def build_layout(rng, n, spec, landmarks="ends", rotate=True):
    """Turn a list of depots into per-robot regions and a landmark list."""
    phi = float(rng.uniform(0.0, 2 * np.pi)) if rotate else 0.0
    Rm = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
    w = np.array([d[2] for d in spec], float)
    cnt = np.floor(n * w / w.sum() + 1e-9).astype(int)
    for k in np.argsort(-(n * w / w.sum() - cnt))[: n - cnt.sum()]:
        cnt[k] += 1
    starts, goals = [], []
    for dep, m in zip(spec, cnt):
        s, g, fw = np.asarray(dep[0], float), np.asarray(dep[1], float), float(dep[3])
        blob = float(dep[4]) if len(dep) > 4 else 45.0
        u = (g - s) / np.linalg.norm(g - s)
        perp = np.array([-u[1], u[0]])
        for _ in range(int(m)):                      # starts: a blob around the depot
            for _try in range(400):
                r, a = blob * np.sqrt(rng.random()), rng.uniform(0, 2 * np.pi)
                p = s + np.array([r * np.cos(a), r * np.sin(a)])
                if all(np.linalg.norm(p - q) >= min(8.0, blob) for q in starts):
                    break
            starts.append(p)
        if int(m) > 0:                               # goals: stratified across the fan
            edges = np.linspace(-fw, fw, int(m) + 1)
            lat = rng.uniform(edges[:-1], edges[1:])
            rng.shuffle(lat)
            for j in range(int(m)):
                goals.append(g + lat[j] * perp + rng.uniform(-40.0, 40.0) * u)
    starts = [CEN + Rm @ p for p in starts]
    goals = [CEN + Rm @ p for p in goals]
    d0 = CEN + Rm @ np.asarray(spec[0][0], float)
    regions = [(((float(p[0] - 2), float(p[0] + 2)), (float(p[1] - 2), float(p[1] + 2))),
                ((float(q[0] - 20), float(q[0] + 20)), (float(q[1] - 20), float(q[1] + 20))))
               for p, q in zip(starts, goals)]
    ends = np.array(starts + goals)
    lo, hi = ends.min(0) - 350.0, ends.max(0) + 350.0
    lms = []
    if landmarks in ("ends", "goals", "oasis"):
        near = ends if landmarks == "ends" else np.array(goals)
        seg = CEN - d0
        seg_len = float(np.linalg.norm(seg))
        seg_u = seg / max(seg_len, 1e-9)
        step = 230.0
        for gx in np.arange(lo[0], hi[0] + 1, step):
            for gy in np.arange(lo[1], hi[1] + 1, step):
                p = np.array([gx + rng.uniform(-50.0, 50.0), gy + rng.uniform(-50.0, 50.0)])
                ok = np.min(np.hypot(near[:, 0] - p[0], near[:, 1] - p[1])) <= 300.0
                if landmarks == "oasis" and not ok:
                    t = float((p - d0) @ seg_u)
                    lat = abs(float((p - d0)[0] * seg_u[1] - (p - d0)[1] * seg_u[0]))
                    ok = (-300.0 <= t <= seg_len - 150.0) and lat <= 160.0
                if ok:
                    lms.append(p)
    else:
        step = float(str(landmarks).split(":")[1])
        for gx in np.arange(lo[0] + rng.uniform(0, step), hi[0] + 1, step):
            for gy in np.arange(lo[1] + rng.uniform(0, step), hi[1] + 1, step):
                lms.append(np.array([gx + rng.uniform(-0.2, 0.2) * step, gy + rng.uniform(-0.2, 0.2) * step]))
    return regions, lms


def make_named_layout(rng, n=20, name="pentagon", landmarks="ends", rotate=True):
    spec = named_spec(name)
    if name in ("hubs4", "pentagon", "hex6"):
        spec = _fit_routes(rng, spec, n)
    return build_layout(rng, n, spec, landmarks=landmarks, rotate=rotate)


def _lm_mode(rng, landmark_spacing):
    """Half the maps have landmarks only near starts and goals, half a sparse uniform grid."""
    return "ends" if rng.random() < 0.5 else "uniform:%.0f" % float(landmark_spacing)


def make_hub_layout(rng, n=20, landmark_spacing=900.0):
    """Random hub map: 4-6 hubs on a jittered ring; every robot travels from one hub to another.
    Three maps in four: one robot per route (robots travel alone). One in four: two robots per
    route (pairs). Routes of different hubs cross, so robots meet others coming from elsewhere."""
    k = int(rng.choice([4, 5, 6]))
    R = float(rng.uniform(600.0, 750.0))
    base = float(rng.uniform(0.0, 360.0))
    hubs = [_pol(base + 360.0 / k * j + rng.uniform(-15.0, 15.0), R + rng.uniform(-80.0, 80.0)) for j in range(k)]
    pairs = [(a, b) for a in range(k) for b in range(k) if a != b]
    order = [pairs[i] for i in rng.permutation(len(pairs))]
    per = 2 if rng.random() < 0.25 else 1
    n_routes = int(np.ceil(n / per))
    routes = [order[i % len(order)] for i in range(n_routes)]
    left = n
    spec = []
    for (a, b) in routes:
        m = min(per, left)
        left -= m
        spec.append((hubs[a], hubs[b], float(m), float(rng.uniform(25.0, 60.0)), 20.0))
    return build_layout(rng, n, spec, landmarks=_lm_mode(rng, landmark_spacing))


def make_depot_layout(rng, n=20, landmark_spacing=900.0, force_kind=None):
    """Random convoy map: fork, merge, crossing depots or a shallow crossing."""
    kind = str(rng.choice(["fork", "merge", "cross", "shallow"], p=[0.30, 0.25, 0.30, 0.15]))
    if force_kind:                                  # "forks": fork maps only (map mix v3f)
        kind = str(force_kind)
    if kind == "fork":                              # one depot, 2-3 destinations
        m = int(rng.choice([2, 3]))
        spread = float(rng.uniform(50.0, 90.0))
        s = np.array([-H, 0.0])
        fw = float(rng.uniform(90.0, 150.0))
        spec = [(s, s + _pol(a, 1500.0), 1.0, fw) for a in np.linspace(-spread / 2, spread / 2, m)]
    elif kind == "merge":                           # 2-3 depots, one destination
        m = int(rng.choice([2, 3]))
        gap = float(rng.uniform(30.0, 45.0))
        fw = float(rng.uniform(220.0, 340.0))
        spec = [(_pol(180.0 + gap * (j - (m - 1) / 2.0)), _pol(0), 1.0, fw) for j in range(m)]
    elif kind == "cross":                           # 2-4 depots through the centre
        m = int(rng.choice([2, 3, 4]))
        fw = float(rng.uniform(150.0, 320.0))
        spec = []
        for j in range(m):
            a = 360.0 / m * j + float(rng.uniform(-15.0, 15.0))
            spec.append((_pol(a), -_pol(a), 1.0, fw))
    else:                                           # two convoys from the same side cross at 35-55 degrees
        off = float(rng.uniform(250.0, 400.0))
        fw = float(rng.uniform(120.0, 200.0))
        spec = [(np.array([-H, off]), np.array([H, -off]), 1.0, fw),
                (np.array([-H, -off]), np.array([H, off]), 1.0, fw)]
    return build_layout(rng, n, spec, landmarks=_lm_mode(rng, landmark_spacing))


def make_layout_for_mode(mode, rng, n=20, landmark_spacing=900.0):
    """Entry point used by swarm_pettingzoo_env._sample_layout."""
    if mode == "hubs":
        return make_hub_layout(rng, n=n, landmark_spacing=landmark_spacing)
    if mode == "depots":
        return make_depot_layout(rng, n=n, landmark_spacing=landmark_spacing)
    if mode == "forks":
        return make_depot_layout(rng, n=n, landmark_spacing=landmark_spacing, force_kind="fork")
    if mode.startswith("scen:"):
        name, _, lm = mode[5:].partition("|")
        return make_named_layout(rng, n=n, name=name, landmarks=(lm or "ends"))
    raise KeyError(mode)


def is_designed(mode):
    return mode in ("hubs", "depots", "forks") or str(mode).startswith("scen:")
