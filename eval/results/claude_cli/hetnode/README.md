# Hetionet node classification: Opus 4.8 rerun on all five draws

Opus 4.8 through `claude -p` (effort low, thinking off, no system prompt, no tools), five draws
(seeds 11, 22, 33, 44, 55), five labelled genes per class, 100 query genes per draw in two prompts of 50.

| Input | PPI | Pathways |
|---|---|---|
| 41 statistics | 0.376 | 0.492 |
| 41 statistics + position line | 0.524 | 0.630 |

Balanced accuracy, mean over the five draws. Reproduce with `python hetnode/score_opus.py`
from `eval/results/claude_cli` (standard library only).

Files (paths relative to `eval/results/claude_cli`):

- `hetnode/prompts/`, `hetnode/prompts_pos/`: the prompts as run, with `manifest.json` (truth, nodes) and `hetnode/splits.json`.
- `hetnode_all.jsonl.gz`: the same 50 prompts as the input file for the runner.
- `run_claude_cli.py`: runner (`THINK_OFF=1 python run_claude_cli.py hetnode_all.jsonl.gz claude-opus-4-8 low 2`).
- `runs/claude-opus-4-8_effort-low_thinkoff/hnode_*.json`, `hpos_*.json`: raw answers with settings and token counts.
- `hetnode/score_opus.py`: scores the answers.
- `intervals/hnode5.py <co-author bundle> .`: bootstrap intervals and paired differences against logistic
  regression and the frozen encoders; needs the co-author's Hetionet bundle (embeddings, features, her answers).
- `nodeds/build_node_ds.py hetA|hetB <out>` (with `HETDIR`): rebuilds the prompts from the edge lists.

The prompts were built with the co-author's `build_het_node.py` and `build_pos.py`, with the seed list
extended from three draws to five. `nodeds/build_node_ds.py` reproduces the statistics prompts exactly;
its position lines can differ in the community numbering with the networkx version (445/173 Louvain
communities against 444/174).
