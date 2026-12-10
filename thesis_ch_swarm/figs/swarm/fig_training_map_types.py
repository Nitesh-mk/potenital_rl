"""The nine map types of training mix v3: one example map per type (same scale) and the share of each type in the mix.
Names are those of the result charts. Geometry (starts, goals, landmarks) comes from training_map_types_geom.json, written by fig_training_map_types_extract.py.
Set HERE to the folder that holds the json to run it elsewhere."""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
HERE = "/root/impl/slides/maps9"
G = json.load(open(f"{HERE}/training_map_types_geom.json"))
SURF, INK, INK2, MUTED, GRID, TRACK = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#d9d8d1", "#ecebe6"
C1, C2, LINE, HEAD = "#2a78d6", "#eb6834", "#b4b2ab", "#6f6d67"
TYPES = [  # example map, name as in the result charts, description of the type, share of training episodes (%)
    (2010, "Hub maps, own route each", "5 or 6 hubs, one robot per route", 20.0),
    (2052, "Any direction", "random starts and goals", 20.0),
    (2095, "Hub maps, shared routes", "4 to 6 hubs, robots share routes", 20.0),
    (2020, "East-west lanes", "half the robots fly each way", 15.0),
    (2000, "One depot", "one convoy that fans out", 10.0),
    (2141, "Fork", "one depot, 2 or 3 destinations", 4.5),
    (2042, "Merge", "2 or 3 depots, one destination", 3.75),
    (2114, "Crossing depots", "2 to 4 convoys cross at the centre", 4.5),
    (2036, "Shallow crossing", "two convoys cross at 35 to 55°", 2.25),
]
assert abs(sum(t[3] for t in TYPES) - 100) < 1e-9
W, H = 16.0, 7.0                                   # figure, inches
ML, GAP, HEADER, BOT = 0.05, 0.42, 0.62, 0.08
TIT, SUB, ROWGAP = 0.30, 0.25, 0.20
pw = (W - 2 * ML - 4 * GAP) / 5                    # panel width
ah = (H - HEADER - BOT - ROWGAP) / 2 - TIT - SUB   # axes height
STRIP = 0.09                                       # bottom share of each map axes kept for the scale bar
PAD = 170.0                                        # metres around the map content
pts = {ms: np.vstack([G[str(ms)]["starts"], G[str(ms)]["goals"], G[str(ms)]["landmarks"]]) for ms, *_ in TYPES}
ext = {ms: p.max(0) - p.min(0) for ms, p in pts.items()}
k = (pw / ah) / (1 - STRIP)                        # x-range per metre of map y-range
yr = max(max(e[1] + PAD for e in ext.values()), max((e[0] + PAD) / k for e in ext.values()))
xr = k * yr; strip_m = yr * STRIP / (1 - STRIP)
print(f"panel {pw:.2f} x {ah:.2f} in; common range {xr:.0f} x {yr:.0f} m (+{strip_m:.0f} m strip)")
plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": SURF, "axes.facecolor": SURF})
fig = plt.figure(figsize=(W, H))
rend = fig.canvas.get_renderer()


def fit(texts, width_in, size):
    """Largest font size <= size at which every text is at most width_in wide."""
    for s in np.arange(size, 6.0, -0.25):
        for t in texts: t.set_fontsize(s)
        if max(t.get_window_extent(rend).width for t in texts) / fig.dpi <= width_in: return s
    return 6.0


titles, subs = [], []
for i, (ms, name, desc, share) in enumerate(TYPES + [(None, "Whole mix", "share of training episodes", None)]):
    r, c = divmod(i, 5)
    x0 = ML + c * (pw + GAP); ytop = H - HEADER - r * (TIT + SUB + ah + ROWGAP)
    titles.append(fig.text(x0 / W, (ytop - 0.02) / H, name, fontsize=13.5, fontweight="bold", color=INK, ha="left", va="top"))
    subs.append(fig.text(x0 / W, (ytop - TIT - 0.02) / H, desc, fontsize=10.6, color=INK2, ha="left", va="top"))
    ax = fig.add_axes([x0 / W, (ytop - TIT - SUB - ah) / H, pw / W, ah / H])
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color(GRID); s.set_linewidth(1.0)
    if ms is None:                                  # the mix: one labelled bar per type
        for s in ax.spines.values(): s.set_visible(False)
        n = len(TYPES); ax.set_xlim(0, 1); ax.set_ylim(n, 0)
        for j, (_, nm, _, sh) in enumerate(TYPES):
            ax.text(0.0, j + 0.34, nm, fontsize=10.2, color=INK, ha="left", va="center")
            ax.text(1.0, j + 0.34, f"{sh:g}%", fontsize=10.2, color=INK, ha="right", va="center", fontweight="bold")
            ax.add_patch(Rectangle((0, j + 0.66), 1.0, 0.17, color=TRACK, lw=0))
            ax.add_patch(Rectangle((0, j + 0.66), sh / 20.0, 0.17, color=C1, lw=0))
        continue
    g = G[str(ms)]; S, E, L = np.array(g["starts"]), np.array(g["goals"]), np.array(g["landmarks"])
    cx, cy = (pts[ms].max(0) + pts[ms].min(0)) / 2
    ax.set_xlim(cx - xr / 2, cx + xr / 2); ax.set_ylim(cy - yr / 2 - strip_m, cy + yr / 2); ax.set_aspect("equal", adjustable="box")
    for j, (a, b) in enumerate(zip(S, E)):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=LINE, lw=0.9, zorder=1, solid_capstyle="round")
        f = 0.28 + 0.16 * ((j * 0.618) % 1.0)              # arrowhead in the first half of the trip, staggered so bundles stay readable
        m = a + f * (b - a); ang = np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0]))
        ax.plot([m[0]], [m[1]], marker=(3, 0, ang - 90), markersize=4.6, color=HEAD, zorder=2, lw=0)
    ax.scatter(L[:, 0], L[:, 1], marker="^", s=17, color=C1, zorder=3, linewidths=0)
    ax.scatter(S[:, 0], S[:, 1], marker="o", s=15, color="k", zorder=4, linewidths=0)
    ax.scatter(E[:, 0], E[:, 1], marker="x", s=24, color=C2, zorder=5, linewidths=1.3)
    xa, ya = cx - xr / 2 + 0.035 * xr, cy - yr / 2 - 0.45 * strip_m
    ax.plot([xa, xa + 500], [ya, ya], color=MUTED, lw=1.6, solid_capstyle="butt", zorder=6)
    ax.text(xa + 500 + 0.025 * xr, ya, "500 m", fontsize=8.6, color=MUTED, ha="left", va="center")
    ax.text(cx + xr / 2 - 0.035 * xr, ya, f"map {ms}", fontsize=8.6, color=MUTED, ha="right", va="center")
st = fit(titles, pw - 0.02, 13.5); ss = fit(subs, pw - 0.02, 10.6); print("title size", st, "sub size", ss)
fig.text(ML / W, 1 - 0.20 / H, "One example of each map type, at the same scale. Each training episode draws a new random map of one type, with 20 robots.",
         fontsize=10.8, color=INK2, ha="left", va="center")
hs = [Line2D([], [], ls="none", marker="o", markerfacecolor="k", markeredgecolor="k", markersize=5, label="start"),
      Line2D([], [], ls="none", marker="x", markeredgecolor=C2, markersize=6.5, markeredgewidth=1.5, label="goal"),
      Line2D([], [], ls="none", marker="^", markerfacecolor=C1, markeredgecolor=C1, markersize=5.5, label="landmark"),
      Line2D([], [], color=LINE, lw=1.3, marker=">", markerfacecolor=HEAD, markeredgecolor=HEAD, markersize=4.8, label="trip from start to goal")]
fig.legend(handles=hs, loc="center right", bbox_to_anchor=(1 - ML / W, 1 - 0.20 / H), ncol=4, frameon=False, fontsize=10.8,
           handletextpad=0.35, columnspacing=1.5, borderaxespad=0, labelcolor=INK2)
fig.savefig(f"{HERE}/training_map_types.png", dpi=150); print("saved")
