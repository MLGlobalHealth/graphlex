# Opus 4.8 reruns through `claude -p`

All paths are relative to `eval/results/claude_cli`. Opus 4.8, one fresh single-turn call per prompt,
no tools. Two settings:

- **thinking off** (`runs/claude-opus-4-8_effort-low_thinkoff/`): effort low, `MAX_THINKING_TOKENS=0`, empty system prompt.
  This is the setting for every number below unless stated.
- **thinking on** (`runs/claude-opus-4-8_defaultsys/`): `claude -p` defaults. Only draws 44 and 55; used for the
  on/off comparison together with the co-author's thinking-on answers for draws 11-33 (not in this repo).

Balanced accuracy throughout. Intervals are 95% bootstrap intervals.

## What is here

| Experiment | Draws (seeds) | Prompts | Answers | Scorer |
|---|---|---|---|---|
| Graph classification, 27 datasets | 11, 22, 33, 44, 55, 66, 77, 88 | `p3draws/out/<dataset>.jsonl.gz` (prompt, truth, LR predictions) | `runs/.../p3_<dataset>_s<seed>.json` | `intervals/p3_draws8.py` |
| Hetionet node classification | 11, 22, 33, 44, 55 | `hetnode/prompts/`, `hetnode/prompts_pos/` | `runs/.../hnode_*.json`, `hpos_*.json` | `hetnode/score_opus.py`, `intervals/hnode5.py` |
| Hetionet joint analysis | 11, 22, 33, 44, 55 | `joint/joint5.jsonl.gz`, `joint/manifest5.json` | `runs/.../jt_*.json` | `joint/score_joint5.py`, `joint/score_joint5_extra.py` |

`hetnode/score_opus.py` and `joint/make_fig_data.py` need only this directory. The other scorers also read
the co-author's files (encoder embeddings, her answers for draws 11-33, `benchmark.csv`) and take that
directory as an argument.

## Numbers, thinking off

**Graph classification, 27 datasets, five labels per class** (`intervals/p3_draws8.py`)

| | Opus 4.8 | LR, 35 statistics | LR, statistics + node-label proportions | Opus - LR + proportions |
|---|---|---|---|---|
| Eight draws | 0.515 [0.442, 0.583] | 0.490 | 0.529 | -0.015 [-0.043, +0.012] |
| Draws 11, 22, 33 | 0.500 | 0.485 | 0.526 | -0.026 [-0.067, +0.011] |

**Hetionet node classification, five labels per class, five draws** (`intervals/hnode5.py`)

| | PPI | Pathways |
|---|---|---|
| Opus 4.8, 41 statistics | 0.376 [0.337, 0.415] | 0.492 [0.453, 0.532] |
| Opus 4.8, 41 statistics + position | 0.524 [0.487, 0.562] | 0.630 [0.592, 0.668] |
| LR, 41 statistics | 0.378 | 0.492 |
| LR on GraphPFN embeddings | 0.448 | 0.662 |
| Opus + position - GraphPFN | +0.076 [+0.025, +0.124] | -0.032 [-0.069, +0.005] |

The `lrpos` row printed by `intervals/hnode5.py` counts each labelled gene among the labelled examples of its
own class. The paper's "41 statistics + position" row (0.400 / 0.604) excludes the gene itself, as the prompt does.

**Hetionet joint analysis, five draws, 800 query genes** (`joint/score_joint5.py`)

| Networks | Opus 4.8 | LR | Neighbour vote |
|---|---|---|---|
| PPI | 0.608 [0.576, 0.639] | 0.544 | 0.615 |
| Pathways | 0.814 [0.788, 0.840] | 0.779 | 0.770 |
| PPI + pathways | 0.863 [0.838, 0.887] | 0.742 | 0.779 |

Both networks minus pathways alone: Opus +0.049 [+0.031, +0.067], LR -0.036 [-0.065, -0.008].
Sign test, both networks against pathways: 51 answers corrected, 12 broken, p = 7e-7; counting each of the
648 distinct genes once, 42 against 11, p = 2e-5.
`joint/joint_160_per_prompt_5draws.csv` is this result in the format of the paper's `assets/data/joint_160_per_prompt.csv`.

## Thinking on minus thinking off, same queries

| Experiment | Off | On | On - off |
|---|---|---|---|
| 27 datasets, draws 44 and 55 | 0.535 | 0.535 | 0.000 [-0.040, +0.041] |
| Hetionet PPI, statistics | 0.376 | 0.344 | -0.032 [-0.070, +0.006] |
| Hetionet PPI, statistics + position | 0.524 | 0.476 | -0.048 [-0.084, -0.009] |
| Hetionet pathways, statistics | 0.492 | 0.562 | +0.070 [+0.034, +0.108] |
| Hetionet pathways, statistics + position | 0.630 | 0.636 | +0.006 [-0.025, +0.037] |
| Joint, PPI | 0.608 | 0.608 | 0.000 [-0.018, +0.017] |
| Joint, pathways | 0.814 | 0.823 | +0.009 [-0.006, +0.024] |
| Joint, PPI + pathways | 0.863 | 0.859 | -0.004 [-0.022, +0.015] |

Scorers: `intervals/p3_draws5_on.py`, `intervals/hnode5.py`, `joint/score_joint5_extra.py`. In the thinking-on
graph-classification answers, four prompts answered as `Q12 CLASS1`; `p3_draws5_on.py` accepts that form.

## Splits for the extra draws

`p3draws/build_p3_draws.py` builds the graph-classification prompts with the benchmark's own
`seed_permutation`, so the splits for seeds 44-88 follow the same rule as 11, 22, 33.
`p3draws/sweep_manifest_seeds11-55.json` is the sweep manifest with entries added for seeds 44 and 55
(all 29 datasets); its entries for 11, 22, 33 are unchanged and the rebuilt query labels match them on 87 of 87.
Pass it with `--manifest` to run other methods on seeds 44 and 55.

## Running

`THINK_OFF=1 python run_claude_cli.py <prompts.jsonl.gz> claude-opus-4-8 low 2` (thinking off);
`DEFAULT_SYS=1 python run_claude_cli.py <prompts.jsonl.gz> claude-opus-4-8 default 2` (thinking on).
Input files: `part3.jsonl.gz` (27 datasets, draws 11-33), `part3_draws.jsonl.gz` (draws 44-88),
`hetnode_all.jsonl.gz`, `joint5_all.jsonl.gz`.
