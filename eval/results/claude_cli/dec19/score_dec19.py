"""Score the 19 Dec runs. Run from eval/results/claude_cli. Standard library only."""
import gzip, json, os, re, glob, random, collections
random.seed(0)
PAT = re.compile(r"^\W*(?:Query\s*|Q)?(\d+)\W*\s+(CLASS\d+)\b", re.I | re.M)
OFF48, ON48, OFF55 = "runs/claude-opus-4-8_effort-low_thinkoff", "runs/claude-opus-4-8_defaultsys", "runs/claude-opus-5-5_effort-low_thinkoff"
def bal(t, p):
    cl = sorted(set(t)); return sum(sum(b == c for a, b in zip(t, p) if a == c) / t.count(c) for c in cl) / len(cl)
def load(run, rid):
    f = f"{run}/{rid}.json"
    if not os.path.exists(f): return None
    j = json.load(open(f)); d = {int(i): c.upper() for i, c in PAT.findall(j["text"] or "")}
    return d, j["models_used"] != [j["model_requested"]] or (j.get("num_turns") or 1) > 1
def mean(x): x = list(x); return sum(x) / len(x) if x else float("nan")
LAB = ["AIDS", "COX2", "MSRC_21", "MSRC_9", "MUTAG", "Mutagenicity", "NCI1", "PROTEINS"]
P27 = sorted(set(json.load(open("statsonly/opus48_cli_thinkoff_3draws.json"))) - {"ENZYMES", "PTC_MR"})
truth, lr = {}, {}
for f in sorted(glob.glob("p3draws/out/*.jsonl.gz")):
    for l in gzip.open(f, "rt"):
        r = json.loads(l); k = (r["dataset"], str(r["seed"])); truth[k] = r["truth"]
        t = [c for _, c in r["truth"]]; lr[k] = bal(t, r["logreg"]["graphlex_comp" if r["dataset"] in LAB else "graphlex"]["pred"])
def p3(run, ds, s):
    a = load(run, ("so_p3_" if ds in LAB else "p3_") + f"{ds}_s{s}")
    if a is None: return None
    d, fb = a; t = truth[(ds, s)]
    return bal([c for _, c in t], [d.get(i, "X") for i, _ in t]), fb, sum(i not in d for i, _ in t)
def ci(val, dd, ss, B=4000):
    f = lambda D, S: mean(mean(val[(d, s)] for s in S) for d in D)
    o = sorted(f([random.choice(dd) for _ in dd], [random.choice(ss) for _ in ss]) for _ in range(B))
    return f"{f(dd, ss):+.3f} [{o[int(.025*B)]:+.3f}, {o[int(.975*B)]:+.3f}]"

print("== Thinking on vs off, graph classification, seeds 44 and 55 (statistics-only prompts for the eight node-label datasets)")
S = ["44", "55"]; on = {(d, s): p3(ON48, d, s) for d in P27 for s in S}; off = {(d, s): p3(OFF48, d, s) for d in P27 for s in S}
assert all(on.values()) and all(off.values()), [k for k in on if not on[k] or not off[k]]
for name, dd in [("27 datasets", P27), ("eight node-label", LAB), ("19 without labels", [d for d in P27 if d not in LAB])]:
    o = mean(mean(off[(d, s)][0] for s in S) for d in dd); n = mean(mean(on[(d, s)][0] for s in S) for d in dd)
    print(f"  {name:18s} off {o:.3f}  on {n:.3f}  on-off {ci({k: on[k][0] - off[k][0] for k in on}, dd, S)}")
print("  unanswered queries: on", sum(v[2] for v in on.values()), "off", sum(v[2] for v in off.values()))

print("\n== 27 datasets, three draws: Opus 5.5 vs Opus 4.8 (thinking off) vs LR same input")
S = ["11", "22", "33"]; rows = []; blocked = {}
for d in P27:
    a5 = [p3(OFF55, d, s) for s in S]; a4 = [p3(OFF48, d, s) for s in S]
    fb = [s for s, a in zip(S, a5) if a[1]]
    if fb: blocked[d] = fb
    rows.append((d, mean(a[0] for a in a4), None if fb else mean(a[0] for a in a5), mean(lr[(d, s)] for s in S), sum(a[2] for a in a5)))
for d, a4, a5, l, miss in rows: print(f"  {d:18s} 4.8 {a4:.3f}  5.5 {'  -- ' if a5 is None else f'{a5:.3f}'}  LR {l:.3f}  {'label' if d in LAB else ''} {'unanswered ' + str(miss) if miss else ''}")
print("  Opus 5.5 stopped by safeguards (seeds):", blocked)
ok = [r for r in rows if r[2] is not None]
for name, sel in [("all answered", ok), ("answered, node-label", [r for r in ok if r[0] in LAB]), ("answered, no labels", [r for r in ok if r[0] not in LAB])]:
    dd = [r[0] for r in sel]
    v = {(d, s): p3(OFF55, d, s)[0] - p3(OFF48, d, s)[0] for d in dd for s in S}; w = {(d, s): p3(OFF55, d, s)[0] - lr[(d, s)] for d in dd for s in S}
    print(f"  {name:22s} n={len(sel):2d}  4.8 {mean(r[1] for r in sel):.3f}  5.5 {mean(r[2] for r in sel):.3f}  LR {mean(r[3] for r in sel):.3f}  5.5-4.8 {ci(v, dd, S)}  5.5-LR {ci(w, dd, S)}"
          f"  5.5>4.8 on {sum(r[2] > r[1] for r in sel)}, 5.5>LR on {sum(r[2] > r[3] for r in sel)}")

print("\n== Hetionet joint analysis, 160 queries x five draws")
man = json.load(open("joint/manifest5.json"))
def jrows(run, pre):
    rs = []; miss = 0; fbs = []
    for k, m in man.items():
        seed, u = k.split("_")
        for c in ["A", "B", "AB"]:
            fn = f"hetionet_seed{seed}_{c}" if u == "orig" else f"hetx_seed{seed}_{u}_{c}"
            d, fb = load(run, pre + fn)
            if fb: fbs.append(fn)
            for i, (_, t) in enumerate(m["truth"]):
                rs.append({"seed": seed, "c": c, "q": (k, i), "t": t, "p": d.get(i, "MISSING"), "lr": m["pred"][f"logreg_{c}"][i], "nv": m["pred"][f"nbrvote_{c}"][i]}); miss += i not in d
    return rs, miss, fbs
def sm(rs, key):
    out = []
    for s in sorted({r["seed"] for r in rs}):
        x = [r for r in rs if r["seed"] == s]; out.append(bal([r["t"] for r in x], [r[key] for r in x]))
    return mean(out)
R = {n: jrows(run, pre) for n, run, pre in [("4.8", OFF48, "jt_"), ("5.5", OFF55, "jt_"), ("4.8 neutral", OFF48, "jtn_")]}
for n, (rs, miss, fbs) in R.items(): print(f"  {n}: unanswered {miss}, safeguard stops {fbs}")
def pboot(a, b, c, B=3000):
    A = [r for r in R[a][0] if r["c"] == c]; Bq = {(r["q"]): r for r in R[b][0] if r["c"] == c}
    pairs = [(r, Bq[r["q"]]) for r in A]; by = collections.defaultdict(list)
    for p in pairs: by[p[0]["seed"]].append(p)
    f = lambda ps: sm([p[0] for p in ps], "p") - sm([p[1] for p in ps], "p")
    o = sorted(f([q for s in by for q in random.choices(by[s], k=len(by[s]))]) for _ in range(B))
    return f"{f(pairs):+.3f} [{o[int(.025*B)]:+.3f}, {o[int(.975*B)]:+.3f}]"
for c, name in [("A", "PPI"), ("B", "Pathways"), ("AB", "PPI + pathways")]:
    g = lambda n, key="p": sm([r for r in R[n][0] if r["c"] == c], key)
    print(f"  {name:15s} 4.8 {g('4.8'):.3f}  5.5 {g('5.5'):.3f}  4.8 neutral {g('4.8 neutral'):.3f}  LR {g('4.8', 'lr'):.3f}  vote {g('4.8', 'nv'):.3f} | 5.5-4.8 {pboot('5.5', '4.8', c)} | neutral-original {pboot('4.8 neutral', '4.8', c)}")
