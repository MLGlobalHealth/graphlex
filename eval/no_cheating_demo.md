# How do we know the LLM isn't cheating? 

**The setup.** We describe a graph using NetworkX statistics (density, degree
distribution, clustering, communities, cycles, centrality) as plain text, and
ask an LLM to classify it. To ensure the LLM doesn't cheat we use synthetic
graphs (rather than famous, well-studied graphs in the literature) from the
following families: random/ER, scale-free/BA, small-world/WS, random-regular,
geometric, community/SBM, Holme–Kim, grid lattice, caveman, and tree.

The LLM performs in-context learning (ICL).  We assign generic class labels and
provide 3 labeled examples per class, using the plain text descriptions. 
Then we ask the LLM to classify 50 new graphs.

As a baseline, we train logistic regression using the NetworkX statistics.

## An example

A **labeled example**:
```
--- EXAMPLE 0 (Class E) ---
Size & connectivity: 59 nodes, 155 edges, density 0.09, 1 connected component(s).
Degree distribution: mean 5.3, max 12, std 2.0, max/mean 2.3; skewness 0.77, kurtosis 0.99, Gini 0.20; rough power-law exponent ~1.4 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.07, transitivity 0.08; 21 triangles, 84 4-cycles.
Distances (largest component): avg path length 2.60, diameter 5, radius 3.
Mixing & community: degree assortativity +0.04; 6 communities (modularity Q = 0.36).
Cores & spectral: degeneracy (max k-core) 4; algebraic connectivity 0.882.
Cycles: 97 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.028 / max 0.111; closeness mean 0.39; eigenvector mean 0.11 / max 0.32.
Null-model contrasts: clustering 0.07 vs ER 0.09 (0.7x) and configuration model 0.08 (0.8x); small-world sigma 0.68, omega 0.83. (small n -> wide.)
```
A **query** to classify:
```
--- QUERY 0 ---
Size & connectivity: 63 nodes, 126 edges, density 0.06, 1 connected component(s).
Degree distribution: mean 4.0, max 4, std 0.0, max/mean 1.0; skewness 0.00, kurtosis 0.00, Gini 0.00; rough power-law exponent ~1.5 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.05, transitivity 0.05; 6 triangles, 11 4-cycles.
Distances (largest component): avg path length 3.13, diameter 5, radius 4.
Mixing & community: degree assortativity n/a; 6 communities (modularity Q = 0.46).
Cores & spectral: degeneracy (max k-core) 4; algebraic connectivity 0.719.
Cycles: 64 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.035 / max 0.047; closeness mean 0.32; eigenvector mean 0.13 / max 0.13.
Null-model contrasts: clustering 0.05 vs ER 0.06 (0.7x) and configuration model 0.04 (1.3x); small-world sigma 0.71, omega 0.86. (small n -> wide.)
```
Answer: this is a random regular graph. 

## Results (chance = 0.10)

| method | accuracy |
|---|---|
| chance | 0.10 |
| **LLM on NetworkX** — anonymized labels, in-context, **zero training** | **0.98** (49/50) |
| logistic regression on NetworkX | 1.00 |

## A deeper look at how the LLM reasoned

The LLM is given only the arbitrary letters `A`–`J` — it is **never told which letter is which family**. From just **3 labeled examples per class**, it inferred each class's structure. Column 3 is **verbatim** what the model wrote; note it reconstructs the correct family for 9 of the 10:

| LLM's label | True family — **NOT shown to the LLM!** | Signature the LLM inferred, verbatim — from only 3 examples/class |
|---|---|---|
| A | caveman | Dense, single-component, extreme clustering (avg ~0.66-0.87) with high modularity — clique/caveman-like cohesive graph |
| B | community / SBM | Moderately dense modular graph, mean degree ~7-10, clustering ≈ transitivity ~0.27, high modularity (~0.55-0.61), connected |
| C | scale-free / BA | Scale-free hubs (max/mean >3, skew >2, degeneracy 2), LOW transitivity (~0.05-0.08) — Barabási-Albert-style graph |
| D | random-regular | Exactly-regular degree 4 (std 0), low clustering, connected — random 4-regular graph |
| E | random / ER | Erdős–Rényi random graph, mean degree ~5, ER-level clustering (~0.06-0.08), low modularity, sigma ~1 |
| F | Holme–Kim | Scale-free hubs PLUS high avg clustering (~0.23-0.52, transitivity ~0.14-0.19) — Holme-Kim clustered scale-free |
| G | grid lattice | No triangles but many 4-cycles, near-regular low degree ~3.5, long paths, positive assortativity — bipartite/grid-like |
| H | tree | Tree (0 cycles, degeneracy 1, mean degree 2, very long paths/large diameter) |
| I | small-world / WS | Near-regular degree ~6, high clustering ~0.45, connected, Watts–Strogatz small-world |
| J | geometric / RGG | Disconnected (multiple components) clustered communities, strong positive assortativity, long paths, tiny algebraic connectivity |

The only family it doesn't name outright is **J** (random-geometric), which it describes as "disconnected clustered communities" — yet it still classifies every J query correctly. It doesn't need the textbook *name*; the structural signature is enough.

## The logic, in one line

Synthetic ⟹ no answer to recall. Anonymized + reshuffled labels ⟹ no name to exploit. Ten classes ⟹ not "three famous names." So **0.98 vs chance 0.10 can only come from reading the verbalized structure and learning the mapping from the examples** — genuine in-context reasoning, nearly matching the non-LLM ceiling (1.00), from prose alone.

## Honest caveats

- **Single seed.** The result is clean (its single error is on the one genuinely confusable pair — BA vs Holme–Kim), but multi-seed before any publication claim.
- **logreg = 1.00** means these families are easily separable, so the point is **not** "LLM beats logreg" — logreg is the *ceiling*. The point is that the LLM **matches** that ceiling through **anonymized** labels, which is what proves it's reading structure rather than reciting names.

*Reproduce: `eval/anon_multiclass.py`; prompt, model answers, and the verbatim signatures in `bench_out/anon_multiclass/` (`prompt.txt`, `manifest.json`, `llm_signatures.txt`).*
