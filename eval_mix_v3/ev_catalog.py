"""Catalogue of new v3 maps: type and sub-type per map seed, and the held-out set (first maps of each
sub-type among seeds 2000+). No simulation."""
import sys, json, collections
sys.path.insert(0, "/root/impl/v3eval")
import ev_common as E
WANT = collections.OrderedDict([("hubs_single", 16), ("hubs_pair", 8), ("any", 16), ("ew", 16), ("conic", 12),
                                ("fork", 8), ("merge", 8), ("cross", 8), ("shallow", 6)])
cat = [E.map_info(ms) for ms in range(2000, 2500)]
cnt = collections.Counter(c["cat"] for c in cat)
print("500 seeds:", dict(cnt))
pick = {k: [c for c in cat if c["cat"] == k][:n] for k, n in WANT.items()}
for k, v in pick.items():
    assert len(v) == WANT[k], (k, len(v))
    print(f"{k:12s} n={len(v):2d} seeds {[c['ms'] for c in v]}")
    print("             ", collections.Counter(c["det"] for c in v).most_common(6), " n_lm", [c["n_lm"] for c in v])
json.dump({"catalog": cat, "heldout": pick}, open(f"{E.OUT}/catalog.json", "w"), indent=0)
print("held-out maps:", sum(len(v) for v in pick.values()))
