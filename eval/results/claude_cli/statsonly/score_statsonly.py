"""Score the reruns with prompts that match the paper's stated protocol (plain header,
statistics + node-composition line; thinking off). Run from eval/results/claude_cli.
No dependencies beyond the standard library."""
import gzip, json, os, re, glob, random, collections
random.seed(0)
PAT = re.compile(r"^\W*(?:Query\s*|Q)?(\d+)\W*\s+(CLASS\d+)\b", re.I | re.M)
R48, R55 = "runs/claude-opus-4-8_effort-low_thinkoff", "runs/claude-opus-5-5_effort-low_thinkoff"
def bal(t, p):
    cl = sorted(set(t)); return sum(sum(b == c for a, b in zip(t, p) if a == c) / t.count(c) for c in cl) / len(cl)
def sc(run, rid, truth):
    f = f"{run}/{rid}.json"
    if not os.path.exists(f): return None
    j = json.load(open(f)); d = {int(i): c.upper() for i, c in PAT.findall(j["text"] or "")}
    if j["models_used"] != [j["model_requested"]]: return ("FALLBACK", j["models_used"])
    return bal([c for _, c in truth], [d.get(i, "X") for i, _ in truth]), sum(i not in d for i, _ in truth)
def mean(x): return sum(x) / len(x) if x else float("nan")
def fmt(x): return "  n/a " if x is None or x != x else f"{x:.3f}"

print("== Seven datasets, five labels, three seeds (new prompts) | previous named-header prompts in brackets")
p3 = json.load(open("modelcmp/part3_small_manifest.json")); tot = collections.defaultdict(list)
for ds, seeds in p3.items():
    row = {}
    for tag, run, pre in [("4.8", R48, "so7_p3_"), ("5.5", R55, "so7_p3_"), ("4.8old", R48, "mc_p3_"), ("5.5old", R55, "mc_p3_")]:
        v = [sc(run, f"{pre}{ds}_seed{s}", x["truth"]) for s, x in seeds.items()]
        if any(a is None for a in v): row[tag] = None
        elif any(a[0] == "FALLBACK" for a in v): row[tag] = "fallback"
        else: row[tag] = mean([a[0] for a in v]); row[tag + "_miss"] = sum(a[1] for a in v)
    row["lr"] = mean([x["logreg_bal"] for x in seeds.values()])
    for k, a in row.items():
        if isinstance(a, float): tot[k].append(a)
    s = lambda k: (row[k] if isinstance(row[k], str) else fmt(row[k]))
    print(f"  {ds:12s} 4.8 {s('4.8')} [{s('4.8old')}]  5.5 {s('5.5')} [{s('5.5old')}]  LR {row['lr']:.3f}  missing {row.get('4.8_miss')}/{row.get('5.5_miss')}")
print("  mean over datasets with a score:", {k: (round(mean(v), 3), len(v)) for k, v in tot.items() if not k.endswith("miss")})

print("\n== Seven datasets, ten labels, Opus 4.8 (new prompts)")
tot = collections.defaultdict(list)
for f in ["statsonly/ten_manifest_a.json", "statsonly/ten_manifest_b.json"]:
    for ds, seeds in json.load(open(f)).items():
        v = [sc(R48, f"so10_{ds}_seed{s}", x["truth"]) for s, x in seeds.items()]
        a = None if any(x is None for x in v) else mean([x[0] for x in v]); lr = mean([x["logreg_bal"] for x in seeds.values()])
        if a is not None: tot["4.8"].append(a); tot["lr"].append(lr)
        print(f"  {ds:12s} 4.8 {fmt(a)}  LR(10) {lr:.3f}")
print("  mean:", {k: (round(mean(v), 3), len(v)) for k, v in tot.items()})

print("\n== Eight node-label datasets, main benchmark splits: Opus 4.8 new (stats + composition) vs old (with per-node detail) vs LR")
v = collections.defaultdict(dict)
for f in sorted(glob.glob("p3draws/out/*.jsonl.gz")):
    for l in gzip.open(f, "rt"):
        r = json.loads(l); k = (r["dataset"], str(r["seed"])); t = [c for _, c in r["truth"]]
        for m in ("graphlex", "graphlex_comp"): v[m][k] = bal(t, r["logreg"][m]["pred"])
        for tag, rid in [("old", r["id"]), ("new", "so_" + r["id"])]:
            a = sc(R48, rid, r["truth"])
            if a: v[tag][k] = a[0]; v[tag + "_miss"][k] = a[1]
LAB = ["AIDS", "COX2", "MSRC_21", "MSRC_9", "MUTAG", "Mutagenicity", "NCI1", "PROTEINS"]
def table(S, label):
    S = [s for s in S if all((d, s) in v["new"] and (d, s) in v["old"] for d in LAB)]
    if not S: print(f"  {label}: incomplete"); return
    st = lambda m, r, dd, ss: mean([mean([v[m][(d, s)] - (v[r][(d, s)] if r else 0) for s in ss]) for d in dd])
    def ci(m, r):
        o = sorted(st(m, r, [random.choice(LAB) for _ in LAB], [random.choice(S) for _ in S]) for _ in range(4000)); return f"{st(m, r, LAB, S):+.3f} [{o[100]:+.3f},{o[3899]:+.3f}]"
    print(f"  -- {label}, draws {S}")
    for d in LAB: print(f"     {d:13s} new {st('new', None, [d], S):.3f}  old {st('old', None, [d], S):.3f}  LR+prop {st('graphlex_comp', None, [d], S):.3f}  LR {st('graphlex', None, [d], S):.3f}")
    print(f"     {'Mean':13s} new {st('new', None, LAB, S):.3f}  old {st('old', None, LAB, S):.3f}  LR+prop {st('graphlex_comp', None, LAB, S):.3f}  LR {st('graphlex', None, LAB, S):.3f}")
    print(f"     new - old {ci('new', 'old')};  new - LR+prop {ci('new', 'graphlex_comp')};  old - LR+prop {ci('old', 'graphlex_comp')}")
    print("     unparsed answers new/old:", sum(v['new_miss'][(d, s)] for d in LAB for s in S), sum(v['old_miss'][(d, s)] for d in LAB for s in S))
table(["11", "22", "33"], "three draws"); table(["11", "22", "33", "44", "55"], "five draws"); table(["11", "22", "33", "44", "55", "66", "77", "88"], "eight draws")
