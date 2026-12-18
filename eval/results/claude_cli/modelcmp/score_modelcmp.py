"""Score the Opus 4.8 vs 5.5 comparison with thinking off (seven datasets, three seeds;
joint analysis on the first 40 query genes per seed). Run from eval/results/claude_cli."""
import json, os, re
import numpy as np
PAT = re.compile(r"^\W*(?:Query\s*|Q)?(\d+)\W*\s+(CLASS\d+)\b", re.I | re.M)
RUN = {"4.8": "runs/claude-opus-4-8_effort-low_thinkoff", "5.5": "runs/claude-opus-5-5_effort-low_thinkoff"}
def bal(t, p):
    t, p = np.array(t), np.array(p)
    return float(np.mean([np.mean(p[t == c] == c) for c in np.unique(t)]))
def score(model, names, truth):
    for n in names:
        f = f"{RUN[model]}/{n}.json"
        if os.path.exists(f): break
    else: return None, None
    a = {int(i): c.upper() for i, c in PAT.findall(json.load(open(f))["text"])}
    t = [c for _, c in truth]
    return bal(t, [a.get(i, "MISSING") for i in range(len(t))]), sum(i not in a for i in range(len(t)))
p3 = json.load(open("modelcmp/part3_small_manifest.json")); rows = {}
print("dataset        4.8    5.5    LR     (missing answers 4.8/5.5)")
for ds, seeds in p3.items():
    r = {}
    for m in RUN:
        v = [score(m, [f"mc_p3_{ds}_seed{s}"], x["truth"]) for s, x in seeds.items()]
        r[m] = (np.mean([a for a, _ in v]) if all(a is not None for a, _ in v) else float("nan"), sum(b or 0 for _, b in v))
    r["lr"] = np.mean([x["logreg_bal"] for x in seeds.values()]); rows[ds] = r
    print(f"{ds:14s} {r['4.8'][0]:.3f}  {r['5.5'][0]:.3f}  {r['lr']:.3f}  {r['4.8'][1]}/{r['5.5'][1]}")
print(f"{'Mean':14s} {np.mean([r['4.8'][0] for r in rows.values()]):.3f}  {np.mean([r['5.5'][0] for r in rows.values()]):.3f}  {np.mean([r['lr'] for r in rows.values()]):.3f}")
print("5.5 > 4.8 on", sum(r['5.5'][0] > r['4.8'][0] for r in rows.values()), "of", len(rows))
man = json.load(open("modelcmp/hetionet_manifest.json"))
print("\njoint, first 40 queries per seed\ncond  4.8    5.5    LR     vote   per-seed 4.8 | 5.5")
for cond in ["A", "B", "AB"]:
    v = {m: [score(m, [f"mc_hetionet_seed{s}_{cond}", f"jt_hetionet_seed{s}_{cond}"], x["truth"]) for s, x in man.items()] for m in RUN}
    mean = lambda m: np.mean([a for a, _ in v[m]]) if all(a is not None for a, _ in v[m]) else float("nan")
    b = {k: np.mean([x["baselines"][f"{k}_{cond}"] for x in man.values()]) for k in ("logreg", "nbrvote")}
    print(f"{cond:5s} {mean('4.8'):.3f}  {mean('5.5'):.3f}  {b['logreg']:.3f}  {b['nbrvote']:.3f}  {[round(a,3) if a is not None else None for a,_ in v['4.8']]} | {[round(a,3) if a is not None else None for a,_ in v['5.5']]}  missing {sum(x or 0 for _,x in v['4.8'])}/{sum(x or 0 for _,x in v['5.5'])}")
