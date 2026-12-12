"""Hetionet joint analysis for five draws of labelled examples (seeds 11..55): the original 40 queries
plus the co-author's 120 extra per seed, conditions A/B/AB, with per-query logistic-regression and neighbour-vote
predictions. Uses the co-author's build.py functions unchanged; her three seeds are checked byte-for-byte."""
import json, os, sys, types, gzip
from collections import Counter
import numpy as np
JD, OUT = sys.argv[1], sys.argv[2]
sys.modules['rdata'] = types.ModuleType('rdata'); sys.path.insert(0, JD); sys.argv = ['build', OUT]
import build as B
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
SEEDS = [11, 22, 33, 44, 55]
ds = B.hetionet(); y, classes = ds["y"], ds["classes"]; nodes = sorted(y)
def unit(seed, tok, shots, qs):
    qset = set(qs); known = {v: y[v] for v in nodes if v not in qset}
    def describe(v, cond):
        kn = {u: c for u, c in known.items() if u != v}
        texts, feats, sets = [], [], []
        for L in ds["conditions"][cond]:
            t, f, s = ds["layers"][L](v, kn, tok); texts.append(t); feats += f; sets.append(s)
        if len(sets) > 1:
            t, f = B.joint_line(sets, kn, classes, tok, ds["conditions"][cond]); texts.append(t); feats += f
        return "\n".join(texts), np.array(feats, float)
    truth = [[i, tok[y[v]]] for i, v in enumerate(qs)]
    man = {"truth": truth, "tok": tok, "queries": [str(v) for v in qs], "shots": [str(v) for v in shots], "baselines": {}, "pred": {}}
    prompts = {}
    for cond in ["A", "B", "AB"]:
        sup = [describe(v, cond) for v in shots]; qry = [describe(v, cond) for v in qs]
        toks = ", ".join(sorted(tok.values()))
        L = [ds["task"].format(nc=len(classes), toks=toks),
             f"Learn the pattern from the labeled examples, then classify each query.\n"
             f"OUTPUT FORMAT: one line per query, exactly '<id> <CLASS>'. No other text.",
             "", "=== LABELED EXAMPLES ==="]
        for v, (t, _) in zip(shots, sup): L.append(f"[{tok[y[v]]}]\nTARGET {ds['item']} = #0\n{t}\n")
        L.append("=== QUERIES (classify each) ===")
        for i, (t, _) in enumerate(qry): L.append(f"Query {i}:\nTARGET {ds['item']} = #0\n{t}\n")
        prompts[cond] = "\n".join(L)
        Xs = np.array([f for _, f in sup]); Xq = np.array([f for _, f in qry]); sc = StandardScaler().fit(Xs)
        lr = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(Xs), [tok[y[v]] for v in shots])
        pred = [str(p) for p in lr.predict(sc.transform(Xq))]; tt = [t for _, t in truth]
        man["baselines"][f"logreg_{cond}"] = B.bal_acc(tt, pred, sorted(tok.values())); man["pred"][f"logreg_{cond}"] = pred
        nv = []
        for v in qs:
            kn = {u: c for u, c in known.items() if u != v}; score = np.zeros(len(classes))
            for Lr in ds["conditions"][cond]:
                _, _, s = ds["layers"][Lr](v, kn, tok); c = Counter(kn[u] for u in s if u in kn); tot = sum(c.values()) or 1
                score += np.array([c.get(kk, 0) / tot for kk in classes])
            nv.append(tok[classes[int(np.argmax(score))]] if score.sum() else tok[classes[0]])
        man["baselines"][f"nbrvote_{cond}"] = B.bal_acc(tt, nv, sorted(tok.values())); man["pred"][f"nbrvote_{cond}"] = nv
    return man, prompts
manifest, recs = {}, []
for seed in SEEDS:
    rng = np.random.default_rng(seed); perm = rng.permutation(len(classes))
    tok = {c: f"CLASS{int(perm[i])}" for i, c in enumerate(classes)}
    by = {c: [v for v in nodes if y[v] == c] for c in classes}
    shots, queries = [], []
    for c in classes:
        pick = rng.permutation(by[c])[:B.K + ds["nq"] // len(classes)]
        shots += [int(v) if isinstance(v, np.integer) else v for v in pick[:B.K]]; queries += [int(v) if isinstance(v, np.integer) else v for v in pick[B.K:]]
    queries = [queries[i] for i in rng.permutation(len(queries))]
    used = set(shots) | set(queries); r2 = np.random.default_rng(seed + 1000)
    extra = {c: list(r2.permutation([v for v in by[c] if v not in used])[:30]) for c in classes}
    chunks = {'orig': queries}
    for k in range(3):
        q = [v for c in classes for v in extra[c][10 * k:10 * k + 10]]; chunks[f'c{k}'] = [q[i] for i in r2.permutation(len(q))]
    for u, qs in chunks.items():
        man, prompts = unit(seed, tok, shots, qs); manifest[f"{seed}_{u}"] = man
        for cond, p in prompts.items():
            rid = f"hetionet_seed{seed}_{cond}" if u == 'orig' else f"hetx_seed{seed}_{u}_{cond}"
            recs.append({"id": "jt_" + rid, "file": rid, "seed": seed, "unit": u, "cond": cond, "prompt": p, "truth": man["truth"]})
        print(seed, u, {a: round(b, 3) for a, b in man["baselines"].items()}, flush=True)
os.makedirs(OUT, exist_ok=True)
json.dump(manifest, open(f"{OUT}/manifest5.json", "w"), indent=1)
with gzip.open(f"{OUT}/joint5.jsonl.gz", "wt") as fh:
    for r in recs: fh.write(json.dumps(r) + "\n")
# checks against the co-author's files
ok = n = 0
for r in recs:
    for f in [f"{JD}/prompts/{r['file']}.txt", f"{JD}/more_queries/prompts/{r['file']}.txt", f"{JD}/more_queries/promptsA/{r['file']}.txt"]:
        if os.path.exists(f): n += 1; ok += open(f).read() == r["prompt"]
print(f"prompts identical to the co-author's: {ok}/{n}")
o = json.load(open(f"{JD}/manifests/hetionet.json")); e = json.load(open(f"{JD}/more_queries/prompts/manifest_extra.json"))
print("orig baselines equal:", all(abs(o[s]["baselines"][k] - manifest[f"{s}_orig"]["baselines"][k]) < 1e-9 for s in o for k in o[s]["baselines"]),
      "| extra preds equal:", all(e[k]["pred"][m] == manifest[k]["pred"][m] for k in e for m in e[k]["pred"]))
