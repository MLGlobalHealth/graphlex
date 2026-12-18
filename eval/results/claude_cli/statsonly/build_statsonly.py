"""Rewrite existing prompts so they match the protocol stated in the paper:
the header names neither dataset nor domain, and each graph is described by the
35 statistics plus (where node categories exist) the node-composition line only.
Removes the 'Key nodes' line, the per-node detail block and every attribute sentence
after the composition sentence. Splits, examples, queries and their order are unchanged.

  python statsonly/build_statsonly.py <dir with ten-label prompt .txt files> [<dir> ...]
Writes statsonly_main.jsonl.gz, statsonly_seven.jsonl.gz, statsonly_ten.jsonl.gz."""
import gzip, json, os, re, sys, glob
LAB = ["AIDS", "COX2", "MSRC_21", "MSRC_9", "MUTAG", "Mutagenicity", "NCI1", "PROTEINS"]
HDR = re.compile(r"^Each item is a network from the '[^']+' domain \([^)]+\); classify it")
COMP = re.compile(r"^(Node composition by \w+ \(\d+ groups\): .*?%\.)(?: |$)")
def strip(p):
    out, skip = [], False
    for ln in HDR.sub("Each item is a network; classify it", p, count=1).split("\n"):
        if ln.startswith("Per-node detail"):
            skip = not ln.startswith("Per-node detail omitted"); continue
        if skip:
            if ln.startswith("  "): continue
            skip = False
        if ln.startswith("Key nodes:"): continue
        m = COMP.match(ln)
        if m: ln = m.group(1)
        out.append(ln)
    s = re.sub(r"\n{3,}", "\n\n", "\n".join(out))
    return s
def check(p, rid):
    for bad in ["neighbors:", "Key nodes", "Edges by", "Ties are", "communities correspond", "cross-", "central positions",
                "peripheral", "domain (", "Per-node"]:
        assert bad not in p, (rid, bad, p[max(0, p.find(bad) - 100):p.find(bad) + 150])
def dump(name, recs):
    for r in recs: check(r["prompt"], r["id"])
    with gzip.open(name, "wt") as g:
        for r in recs: g.write(json.dumps(r) + "\n")
    print(name, len(recs), "prompts", sum(len(r["prompt"]) for r in recs), "chars")
main = []
for f in ["part3.jsonl.gz", "part3_draws.jsonl.gz"]:
    for l in gzip.open(f, "rt"):
        r = json.loads(l)
        ds = r["id"][3:].rsplit("_s", 1)[0]
        if ds in LAB:
            main.append({"id": "so_" + r["id"], "prompt": strip(r["prompt"]), "truth": r.get("truth"), "src_chars": len(r["prompt"])})
dump("statsonly_main.jsonl.gz", main)
seven = [{"id": "so7_" + r["id"][3:], "prompt": strip(r["prompt"])} for r in map(json.loads, gzip.open("modelcmp_p3.jsonl.gz", "rt"))]
dump("statsonly_seven.jsonl.gz", seven)
ten = []
for d in sys.argv[1:]:
    for f in sorted(glob.glob(d + "/p3_10_*.txt")):
        ten.append({"id": "so10_" + os.path.basename(f)[6:-4], "prompt": strip(open(f).read())})
if ten: dump("statsonly_ten.jsonl.gz", ten)
