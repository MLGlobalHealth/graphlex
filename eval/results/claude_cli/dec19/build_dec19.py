"""Prompt files for the 19 Dec runs (run from eval/results/claude_cli).
 thinkon_so.jsonl.gz   statistics-only prompts, eight node-label datasets, seeds 44 and 55 (the seeds of the thinking on/off table)
 p3_27_3draws.jsonl.gz the 27 datasets, seeds 11-33: original prompts for the 19 without node labels, statistics-only prompts for the eight
 joint5_neutral.jsonl.gz  joint5_all prompts with domain words replaced (no genes, proteins, pathways)"""
import gzip, json, re
def rd(f): return [json.loads(l) for l in gzip.open(f, "rt")]
def wr(f, rows):
    with gzip.open(f, "wt") as fh:
        for r in rows: fh.write(json.dumps(r) + "\n")
    print(f, len(rows))
so = rd("statsonly_main.jsonl.gz")
wr("thinkon_so.jsonl.gz", [r for r in so if r["id"].rsplit("_s", 1)[1] in ("44", "55")])
keep = set(json.load(open("statsonly/opus48_cli_thinkoff_3draws.json"))) - {"ENZYMES", "PTC_MR"}   # not among the paper's 27
eight = {r["id"][len("so_p3_"):].rsplit("_s", 1)[0] for r in so}
p3 = [{"id": r["id"], "prompt": r["prompt"]} for r in rd("part3.jsonl.gz") if r["dataset"] in keep and r["dataset"] not in eight]
p3 += [{"id": r["id"], "prompt": r["prompt"]} for r in so if r["id"].rsplit("_s", 1)[1] in ("11", "22", "33")]
assert len(keep) == 27 and len(eight) == 8 and len(p3) == 81, (len(keep), len(eight), len(p3))
wr("p3_27_3draws.jsonl.gz", p3)
OLD_HEAD = ("Each item is a GENE (protein) in a human gene network, anonymised. Two networks over the same genes are described: "
            "physical protein interactions and shared pathway membership. Classify the TARGET gene (#0) into one of 4 molecular-function classes: ")
NEW_HEAD = ("Each item is a NODE in an anonymised network. Two networks over the same nodes are described: "
            "direct links (A) and shared group membership (B). Classify the TARGET node (#0) into one of 4 classes: ")
SUBS = [("Known classes of other genes are given", "Known classes of other nodes are given"),
        ("TARGET GENE = #0", "TARGET NODE = #0"),
        ("Network A (physical protein interactions): #0 interacts with", "Network A (direct links): #0 is linked to"),
        (" proteins (more than ", " nodes (more than "), ("% of genes)", "% of nodes)"),
        ("of these partners have a known class", "of these neighbours have a known class"),
        ("best-connected partners", "best-connected neighbours"),
        ("Network B (shared pathway membership)", "Network B (shared group membership)"),
        ("closest pathway partners", "closest group neighbours"),
        (" pathways", " groups"), (" pathway ", " group "), (" genes", " nodes")]
out = []
for r in rd("joint5_all.jsonl.gz"):
    p = r["prompt"]; assert p.startswith(OLD_HEAD), r["id"]
    p = NEW_HEAD + p[len(OLD_HEAD):]
    for a, b in SUBS: p = p.replace(a, b)
    bad = re.findall(r"(?i)gene|protein|pathway|molecul|human|interact|partner", p)
    assert not bad, (r["id"], set(bad))
    out.append({"id": r["id"].replace("jt_", "jtn_", 1), "prompt": p})
wr("joint5_neutral.jsonl.gz", out)
print(out[2]["prompt"][:1700])
