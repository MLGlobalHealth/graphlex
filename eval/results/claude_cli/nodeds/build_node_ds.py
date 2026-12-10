"""Node classification on further networks, with the Hetionet node description unchanged.

Generalises the co-author's build_het_node.py (41 statistics) and build_pos.py (position
line) to any single network. Protocol is the same: 25 query nodes per class per draw,
five draws (seeds 11..55), five labelled nodes per class, queries in chunks of 50,
hidden class names, structure only (node features of the dataset are not used).

  python build_node_ds.py <Cora|Photo|Actor|hetA|hetB> <out dir> [workers]

hetA / hetB rebuild the Hetionet prompts from $HETDIR/graph/{A,B}.edgelist + labels.csv,
to check that this script reproduces the original prompts.

Outputs in <out dir>:
  graph/A.edgelist, graph/labels.csv, splits.json     (inputs for the encoder script)
  feats.npz        ego35 + node6 for the nodes used, community ids
  manifest.json    per prompt: truth, nodes, and per-query predictions of the baselines
  prompts.jsonl.gz records {id, prompt, truth} for run_claude_cli.py
"""
import csv, gzip, json, os, sys, time
from collections import Counter
from multiprocessing import Pool
import numpy as np
import networkx as nx
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from graphlex import facts, verbalize, feature_vector, SCALAR_GROUPS

DS, OUT = sys.argv[1], sys.argv[2]
WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 8
SEEDS = [11, 22, 33, 44, 55]
NQ_PER_CLASS, K, EGO, CHUNK = 25, 5, 25, 50
NODE6 = ["degree", "betweenness", "closeness", "eigenvector centrality", "local clustering", "k-core number"]


def bal_acc(t, p):
    t, p = np.asarray(t), np.asarray(p)
    return float(np.mean([np.mean(p[t == c] == c) for c in np.unique(t)]))


def load():
    if DS in ("hetA", "hetB"):
        d = os.environ["HETDIR"]
        y = np.loadtxt(os.path.join(d, "graph", "labels.csv"), delimiter=",", skiprows=1, usecols=2, dtype=int)
        G = nx.Graph(); G.add_nodes_from(range(len(y)))
        G.add_edges_from(nx.read_edgelist(os.path.join(d, "graph", f"{DS[-1]}.edgelist"), nodetype=int).edges())
        return G, y
    from torch_geometric.datasets import Planetoid, Amazon, Actor
    root = os.environ.get("PYG_ROOT", os.path.join(os.path.dirname(os.path.abspath(OUT)), "pyg"))
    ds = {"Cora": lambda: Planetoid(root, "Cora"), "Photo": lambda: Amazon(root, "Photo"),
          "Actor": lambda: Actor(os.path.join(root, "Actor"))}[DS]()
    d = ds[0]; y = d.y.numpy().astype(int); ei = d.edge_index.numpy()
    G = nx.Graph(); G.add_nodes_from(range(len(y)))
    G.add_edges_from((int(a), int(b)) for a, b in ei.T if a != b)
    return G, y


def ego(G, v):
    """v plus its nearest nodes within two hops, up to EGO nodes (by hop, then degree)."""
    n1 = sorted(G.neighbors(v), key=lambda u: (-G.degree(u), u))
    keep = [v] + n1[:EGO - 1]
    if len(keep) < EGO:
        seen = set(keep) | set(n1)
        n2 = sorted({w for u in n1 for w in G.neighbors(u)} - seen, key=lambda u: (-G.degree(u), u))
        keep += n2[:EGO - len(keep)]
    return G.subgraph(keep).copy()


def node6(G):
    t0 = time.time(); bc = nx.betweenness_centrality(G); print("  betweenness", round(time.time() - t0), "s", flush=True)
    t0 = time.time(); cl = nx.closeness_centrality(G); print("  closeness", round(time.time() - t0), "s", flush=True)
    try:
        ev = nx.eigenvector_centrality_numpy(G); print("  eigenvector: numpy", flush=True)
    except Exception as e:
        ev = nx.eigenvector_centrality(G, max_iter=2000); print("  eigenvector: power iteration", type(e).__name__, flush=True)
    cc = nx.clustering(G); kc = nx.core_number(G)
    return np.array([[G.degree(v), bc[v], cl[v], ev[v], cc[v], kc[v]] for v in range(G.number_of_nodes())], float)


_G = None
def ego_job(v):
    E = ego(_G, v)
    if E.number_of_nodes() < 2:
        return v, np.zeros(35), "The node has no neighbours in this network."
    f = facts(E, nodes=False)
    return (v, np.nan_to_num(np.array(feature_vector(f, SCALAR_GROUPS), float)),
            verbalize(f, focus="structure", groups=SCALAR_GROUPS).replace("\n", " "))


def fmt(x):
    return f"{x:.3g}" if abs(x) < 1000 else f"{x:.0f}"


def main():
    global _G
    os.makedirs(os.path.join(OUT, "graph"), exist_ok=True)
    G, y = load(); _G = G
    N = G.number_of_nodes(); C = int(y.max()) + 1
    print(DS, "nodes", N, "edges", G.number_of_edges(), "classes", C, "class sizes", np.bincount(y).tolist(),
          "isolated", sum(1 for v in G if G.degree(v) == 0), "networkx", nx.__version__, flush=True)
    nx.write_edgelist(G, os.path.join(OUT, "graph", "A.edgelist"), data=False)
    with open(os.path.join(OUT, "graph", "labels.csv"), "w") as f:
        w = csv.writer(f); w.writerow(["node", "name", "label", "class"])
        for i in range(N):
            w.writerow([i, i, int(y[i]), f"c{int(y[i])}"])

    # Splits: as build_het_node.py (fixed 25/class test set per draw; per-class random train order from the rest).
    splits = {}
    for s in SEEDS:
        rng = np.random.RandomState(s)
        test, order = [], {}
        for c in range(C):
            p = rng.permutation(np.where(y == c)[0]).tolist()
            test += p[:NQ_PER_CLASS]; order[c] = p[NQ_PER_CLASS:]
        rng.shuffle(test)
        splits[s] = {"test": test, "train_order": order}
    json.dump({"classes": [f"c{c}" for c in range(C)], "seeds": SEEDS, "budgets": [K], "splits": splits},
              open(os.path.join(OUT, "splits.json"), "w"))

    def train_idx(s):
        o = splits[s]["train_order"]
        return [i for c in o for i in o[c][:K]]

    used = sorted({v for s in SEEDS for v in splits[s]["test"] + train_idx(s)})
    print("nodes described", len(used), flush=True)
    six = node6(G)
    t0 = time.time()
    with Pool(WORKERS) as pool:
        res = pool.map(ego_job, used, chunksize=8)
    print("  ego statistics", round(time.time() - t0), "s", flush=True)
    ego35 = np.zeros((N, 35)); text = {}
    for v, vec, tx in res:
        ego35[v] = vec; text[v] = tx
    S = np.hstack([ego35, six])

    com = nx.community.louvain_communities(G, seed=0); cid = np.zeros(N, int)
    for j, c in enumerate(com):
        for v in c:
            cid[v] = j
    A = nx.to_scipy_sparse_array(G, nodelist=range(N), format="csr")
    np.savez(os.path.join(OUT, "feats.npz"), y=y, used=np.array(used), A_ego35=ego35, A_node6=six, cid=cid)
    print("communities", len(com), flush=True)

    def node_text(v):
        own = ", ".join(f"{n} {fmt(x)}" for n, x in zip(NODE6, six[v]))
        return (f"Neighbourhood (up to {EGO} nearest nodes within two hops): {text[v]} "
                f"The node in the whole network: {own}.")

    manifest, recs, base = {}, [], {m: [] for m in ("lr", "lrpos", "nbrvote")}
    for s in SEEDS:
        t = np.array(train_idx(s)); te = splits[s]["test"]; yt = y[t]
        # Baselines at five labels per class (as build_het_node.py / pos_test.py 'stats+both').
        X = StandardScaler().fit(S[t]).transform(S)
        nb = (A @ A[t].T).toarray()
        comm = np.array([[np.sum((cid[t] == cid[v]) & (yt == c)) for c in range(C)] for v in range(N)], float)
        over = np.stack([nb[:, yt == c].sum(1) for c in range(C)], 1)
        Z = np.hstack([X, np.log1p(comm), np.log1p(over)])
        pred = {"lr": LogisticRegression(max_iter=5000).fit(X[t], yt).predict(X[te]),
                "lrpos": LogisticRegression(max_iter=5000).fit(Z[t], yt).predict(Z[te])}
        trs = set(t.tolist()); rngv = np.random.RandomState(s); pv = []
        for v in te:
            c = Counter(y[u] for u in G.neighbors(v) if u in trs)
            pv.append(max(sorted(c), key=lambda j: c[j]) if c else int(rngv.randint(C)))
        pred["nbrvote"] = np.array(pv)
        for m in pred:
            base[m].append(bal_acc(y[te], pred[m]))

        rng = np.random.RandomState(1000 + s)
        perm = rng.permutation(C)
        tok = {c: f"CLASS{int(perm[c])}" for c in range(C)}
        shots = t.tolist(); rng.shuffle(shots)
        ts = np.array(shots); yts = y[ts]; order = sorted(tok.values())
        nbs = (A @ A[ts].T).toarray()

        def line(v):
            same = {tok[c]: int(np.sum((cid[ts] == cid[v]) & (yts == c) & (ts != v))) for c in range(C)}
            sh = {tok[c]: int(nbs[v, (yts == c) & (ts != v)].sum()) for c in range(C)}
            return (f"Position: the node is in community {cid[v]} of {len(com)} (size {len(com[cid[v]])}); labelled examples in the same community: "
                    + ", ".join(f"{c} {same[c]}" for c in order) + "; neighbours shared with labelled examples: "
                    + ", ".join(f"{c} {sh[c]}" for c in order) + ".")

        head = (f"Each item is a node in one network. Classify each query node into one of {C} classes: "
                f"{', '.join(sorted(tok.values()))}. Class names are hidden. Learn the pattern from the "
                f"labelled examples, then classify each query.\n"
                f"OUTPUT FORMAT: one line per query, exactly '<id> <CLASS>'. No other text.\n\n")
        mark = "=== LABELLED EXAMPLES ==="
        exb = [f"[{tok[y[v]]}]\n{node_text(v)}" for v in shots]
        for part in range(0, len(te), CHUNK):
            qs = te[part:part + CHUNK]
            qb = [f"Query {i}:\n{node_text(v)}" for i, v in enumerate(qs)]
            truth = [[i, tok[y[v]]] for i, v in enumerate(qs)]
            bp = {m: [tok[int(pred[m][part + i])] for i in range(len(qs))] for m in pred}
            p_stats = head + mark + "\n" + "\n".join(b + "\n" for b in exb) + "\n=== QUERIES (classify each) ===\n" + "\n".join(b + "\n" for b in qb)
            p_pos = (head + mark + "\n" + "\n\n".join(b + "\n" + line(v) for b, v in zip(exb, shots))
                     + "\n\n=== QUERIES (classify each) ===\n" + "\n\n".join(b + "\n" + line(v) for b, v in zip(qb, qs)) + "\n")
            for kind, p in (("stats", p_stats), ("pos", p_pos)):
                name = f"nd_{DS}_{kind}_seed{s}_part{part // CHUNK}"
                manifest[name] = {"truth": truth, "nodes": qs, "seed": s, "kind": kind, "baseline_pred": bp}
                recs.append({"id": name, "prompt": p, "truth": truth})
    json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w"))
    with gzip.open(os.path.join(OUT, "prompts.jsonl.gz"), "wt") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    json.dump({m: [float(np.mean(v)), v] for m, v in base.items()}, open(os.path.join(OUT, "baselines.json"), "w"))
    print("prompts", len(recs), "chars", min(len(r["prompt"]) for r in recs), max(len(r["prompt"]) for r in recs))
    print("baselines (balanced accuracy, mean of draws; chance %.3f):" % (1 / C), {m: round(float(np.mean(v)), 3) for m, v in base.items()})


if __name__ == "__main__":
    main()
