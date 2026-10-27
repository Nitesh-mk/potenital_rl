"""Summarize mixed_eval results: RL vs best single fixed threshold vs per-type threshold."""
import json, glob, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import mixed_eval as M

res = {}
for f in glob.glob("mixed_eval/res_s*.json"):
    res.update(json.load(open(f)))
TYPES = M.TYPES
TLAB = {"random_encounter": "East–west", "random_100": "Any direction", "flows": "Big flows map"}
GN = [f"gate {g[0]:.2f}/{g[1]:.2f}" for g in M.GATES]


def tune_score(t, g):
    return np.mean([res[f"tune|{t}|{ms}|{ms}|{g}"]["phys_4x"] for ms in M.TUNE[t]])


ts = {t: {g: tune_score(t, g) for g in GN} for t in TYPES}
per_type = {t: max(ts[t], key=ts[t].get) for t in TYPES}
# single fixed gate: smallest mean regret vs the per-type best (types weighted equally)
regret = {g: np.mean([ts[t][per_type[t]] - ts[t][g] for t in TYPES]) for g in GN}
single = min(regret, key=regret.get)


def held(t, name, f="phys_4x"):
    return np.array([res[f"held|{t}|{ms}|{ms + 101 * k}|{name}"][f]
                     for ms in M.HELD[t] for k in range(2)])


POL = list(M.POLICIES)
rows = {}
for name in ["gate 0.95/0.70", "gate 0.85/0.70", "per-type gate"] + POL:
    rows[name] = {}
    for t in TYPES:
        x = held(t, per_type[t]) if name == "per-type gate" else held(t, name)
        d = x - held(t, single)
        rows[name][t] = dict(d=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))),
                             wins=int((d > 0).sum()), n=len(d), score=float(x.mean()))
        for f in ("arrival", "rms_err", "goals_frac", "in_swarm"):
            rows[name][t][f] = float((held(t, per_type[t], f) if name == "per-type gate" else held(t, name, f)).mean())
    rows[name]["overall"] = dict(d=float(np.mean([rows[name][t]["d"] for t in TYPES])),
                                 se=float(np.sqrt(sum(rows[name][t]["se"] ** 2 for t in TYPES)) / 3))
base = {t: dict(score=float(held(t, single).mean()), arrival=float(held(t, single, "arrival").mean()),
                rms_err=float(held(t, single, "rms_err").mean())) for t in TYPES}

print("tuning scores (phys_4x, 4 maps/type):")
for g in GN:
    print(f"  {g}  " + "  ".join(f"{TLAB[t]:>14s} {ts[t][g]:8.1f}" for t in TYPES) + f"   mean regret {regret[g]:6.1f}")
print("per-type best:", per_type, "  single fixed:", single)
print("\nheld-out, paired difference vs single fixed gate", single, "(+ = better):")
for name, r in rows.items():
    print(f"  {name:30s} " + "  ".join(f"{TLAB[t]:>13s} {r[t]['d']:+7.1f} ± {r[t]['se']:4.1f} ({r[t]['wins']}/{r[t]['n']})" for t in TYPES)
          + f"   overall {r['overall']['d']:+6.1f} ± {r['overall']['se']:.1f}")
print("\nheld-out means:")
for name, r in list(rows.items()) + [("single " + single, base)]:
    print(f"  {name:30s} " + "  ".join(f"{TLAB[t]}: score {r[t]['score']:7.1f} arr {r[t]['arrival']:6.1f} rms {r[t]['rms_err']:5.1f}" for t in TYPES))
json.dump(dict(per_type=per_type, single=single, tune=ts, regret=regret, held=rows, base=base),
          open("mixed_eval/summary.json", "w"), indent=1)

# plot
show = [("per-type gate", "Per-type threshold (oracle)", "#eb6834"), ("mix_A", "RL mix_A (from scratch)", "#7fb2ec"),
        ("mix_B", "RL mix_B (warm start)", "#2a78d6"), ("rrf_R3 (12-robot, E-W only)", "RL rrf_R3 (old, E–W only)", "#9aa5b4")]
groups = list(TYPES) + ["overall"]
fig, ax = plt.subplots(figsize=(12, 5.2))
w = 0.2
for i, (key, lab, col) in enumerate(show):
    xs = np.arange(len(groups)) + (i - 1.5) * w
    ys = [rows[key][g]["d"] for g in groups]; es = [rows[key][g]["se"] for g in groups]
    ax.bar(xs, ys, w * 0.92, yerr=es, color=col, capsize=3, label=lab)
    for x, y in zip(xs, ys):
        ax.text(x, y + (2 if y >= 0 else -2), f"{y:+.0f}", ha="center", va="bottom" if y >= 0 else "top", fontsize=8)
ax.axhline(0, color="#14213D", lw=1.2)
ax.set_xticks(range(len(groups)))
ax.set_xticklabels([TLAB.get(g, "Overall (types equal)") for g in groups])
ax.set_ylabel(f"Δ phys_4x vs best single fixed threshold ({single.split()[1]})\nhigher = better")
ax.set_title("Held-out maps, 20 robots: 6 maps × 2 noise seeds per type, paired, ±1 SE", loc="left", fontsize=11)
ax.legend(fontsize=9, frameon=False, ncol=2, loc="lower left")
ax.grid(axis="y", alpha=.25)
lo = min(rows[k][g]["d"] - rows[k][g]["se"] for k, *_ in show for g in groups)
ax.set_ylim(max(lo - 15, -400), None)
fig.tight_layout(); fig.savefig("mixed_eval/mixed_heldout.png", dpi=150)
