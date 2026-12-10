"""Balanced accuracy of Opus 4.8 (claude -p, thinking off) on the Hetionet node task, five draws.

  python hetnode/score_opus.py      (run from eval/results/claude_cli; standard library only)

hnode = 41 statistics, hpos = 41 statistics + position line; A = PPI, B = pathways, AB = both.
"""
import json, os, re
HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "runs", "claude-opus-4-8_effort-low_thinkoff")
PAT = re.compile(r"^\W*(?:Query\s*)?(\d+)\W*\s+(CLASS\d+)\b", re.I | re.M)
for pre, mf in [("hnode", "manifest.json"), ("hpos", os.path.join("prompts_pos", "manifest.json"))]:
    m = json.load(open(os.path.join(HERE, mf)))
    for c in ["A", "B", "AB"]:
        accs = []
        for s in ["11", "22", "33", "44", "55"]:
            t, p = [], []
            for k in sorted(x for x in m if x.startswith(f"{pre}_{c}_seed{s}_part")):
                a = {int(i): v.upper() for i, v in PAT.findall(json.load(open(os.path.join(RUNS, k + ".json")))["text"])}
                for i, v in m[k]["truth"]:
                    t.append(v); p.append(a.get(i, "NA"))
            if t:
                cl = sorted(set(t))
                accs.append(sum(sum(pp == tt == q for tt, pp in zip(t, p)) / t.count(q) for q in cl) / len(cl))
        if accs:
            print(f"{pre:5s} {c:2s} {len(accs)} draws  mean {sum(accs) / len(accs):.3f}  per draw {[round(x, 2) for x in accs]}")
