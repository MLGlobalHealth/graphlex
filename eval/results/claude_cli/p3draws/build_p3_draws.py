"""Part 3 prompts for extra draws (seeds), built with the co-author's own functions (read-only import of
graph-benchmark/run_benchmark.py and its graphlex checkout), plus logistic-regression predictions
(35 statistics; 35 statistics + node-type proportions) at 5 labels on the same shots and queries.
Seeds 11/22/33 are rebuilt too and compared with her committed part3.jsonl.gz."""
import gzip, json, sys, os, time
from pathlib import Path
import numpy as np
JR = Path(os.environ['GRAPH_BENCHMARK'])  # checkout of the co-author's graph-benchmark
sys.path[:0] = [str(JR), str(JR/'external/graphlex'), str(JR/'external/graphlex/eval')]
import run_benchmark as rb
OUT = Path(sys.argv[1]); name = sys.argv[2]; SEEDS = [int(s) for s in sys.argv[3].split(',')]; W = int(sys.argv[4])
TU = os.environ['TU_ROOT']

def one(args):
    data, cats, na = args
    rb.guard_algebraic_connectivity()
    from graphlex import facts
    from _common import to_nx
    return facts(to_nx(data, cats), node_attrs=na)

def main():
    from graphlex import verbalize, feature_vector
    from _common import node_cats
    ref = {}
    for l in gzip.open(JR/'llm/prompts/part3.jsonl.gz'):
        r = json.loads(l); ref[r['id']] = r
    ds = rb.load_tu(TU, name); idx, y = rb.load_selection(ds); classes = sorted(set(y.tolist()))
    ncat_all = max((node_cats(ds[i])[1] for i in idx), default=0); comp_ok = 0 < ncat_all <= rb.MAX_NCAT
    recs, rep = [], []
    for seed in SEEDS:
        t0 = time.time()
        pos, spc, shot, q = rb.seed_permutation(y, classes, seed)
        assert sorted(rb.support_at(pos, classes, q, "5", spc)) == sorted(shot)
        used = sorted(set(shot + q))
        cc = {j: node_cats(ds[idx[j]]) for j in used}
        ncat = max((cc[j][1] for j in used), default=0)
        if ncat > rb.MAX_NCAT: cc = {j: (None, 0) for j in used}
        has_attr = any(cc[j][0] is not None for j in used); na = ["type"] if has_attr else []
        jobs = [(ds[idx[j]], cc[j][0], na) for j in used]
        if W > 1:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(W, mp_context=mp.get_context("spawn")) as ex: out = list(ex.map(one, jobs, chunksize=4))
        else: out = [one(j) for j in jobs]
        fc = dict(zip(used, out)); focus = "all" if has_attr else "structure"
        labels = [f"CLASS{c}" for c in classes]
        task = (f"Each item is a network; classify it into one of {len(classes)}: "
                f"{', '.join(labels)}. Learn the pattern from the labeled examples, "
                f"then classify each query.\n"
                f"OUTPUT FORMAT: one line per query, exactly '<id> <CLASS>'. No other text.")
        L = [task, "", "=== LABELED EXAMPLES ==="]
        L += [f"[CLASS{y[j]}]\n{verbalize(fc[j], focus=focus)}\n" for j in shot]
        L.append("=== QUERIES (classify each) ===")
        L += [f"Query {i}:\n{verbalize(fc[j], focus=focus)}\n" for i, j in enumerate(q)]
        # logistic regression on the same graphs
        X35 = {j: np.nan_to_num(np.array(feature_vector(fc[j]), dtype=np.float64)) for j in used}
        def comp(j):
            v = np.zeros(ncat_all if comp_ok else 0)
            c = node_cats(ds[idx[j]])[0] if comp_ok else None
            if c is not None and len(c): b = np.bincount(c, minlength=ncat_all).astype(float); v = b / b.sum()
            return v
        lr = {}
        for m in ('graphlex', 'graphlex_comp'):
            f = (lambda j: X35[j]) if m == 'graphlex' else (lambda j: np.hstack([X35[j], comp(j)]))
            pred = rb.fit_predict(np.stack([f(j) for j in shot]), y[shot], np.stack([f(j) for j in q]))
            lr[m] = {'pred': [f"CLASS{int(p)}" for p in pred], 'balanced_accuracy': rb.score(y[q], pred)[0]}
        rid = f"p3_{name}_s{seed}"; prompt = "\n".join(L)
        recs.append(dict(id=rid, part="part3", condition="verbal_anon_noname", dataset=name, seed=seed, draw=0, prompt=prompt,
                         truth=[[i, f"CLASS{y[j]}"] for i, j in enumerate(q)], labels=labels, logreg=lr,
                         meta={"spc": spc, "n_classes": len(classes), "node_label_proportions": has_attr}))
        same = (ref[rid]['prompt'] == prompt and ref[rid]['truth'] == recs[-1]['truth']) if rid in ref else None
        rep.append(dict(id=rid, identical_to_committed=same, chars=len(prompt), secs=round(time.time()-t0), lr=lr['graphlex']['balanced_accuracy'], lr_comp=lr['graphlex_comp']['balanced_accuracy']))
        print(rep[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT/f'{name}.jsonl.gz', 'wt') as fh:
        for r in recs: fh.write(json.dumps(r, sort_keys=True) + "\n")
    json.dump(rep, open(OUT/f'{name}.report.json', 'w'), indent=1)

if __name__ == '__main__': main()
