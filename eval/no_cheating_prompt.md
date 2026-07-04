# The verbatim prompt — 10-class anonymized "no-cheating" test

This is the **exact text handed to the LLM** in the [no-cheating demo](no_cheating_demo.md): an instruction line, **30 labeled examples** (3 per class × 10 classes, labels `A`–`J` — the letter↔family key is *not* given), then **50 queries** to classify. Each graph appears only as its deterministic NetworkX/graphlex statistics. Reproduced byte-for-byte from `bench_out/anon_multiclass/prompt.txt` (884 lines).

```text
You are classifying networks into 10 structural classes labeled A, B, C, D, E, F, G, H, I, J. The class labels are ARBITRARY codes (a different random assignment each run) — you must infer what structural pattern each letter denotes from the labeled examples, then classify the queries. You are given only a deterministic structural description of each network.

30 labeled examples (3 per class):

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

--- EXAMPLE 1 (Class E) ---
Size & connectivity: 74 nodes, 210 edges, density 0.08, 1 connected component(s).
Degree distribution: mean 5.7, max 10, std 2.1, max/mean 1.8; skewness 0.09, kurtosis -0.54, Gini 0.21; rough power-law exponent ~1.4 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.08, transitivity 0.07; 27 triangles, 90 4-cycles.
Distances (largest component): avg path length 2.61, diameter 5, radius 3.
Mixing & community: degree assortativity -0.06; 5 communities (modularity Q = 0.34).
Cores & spectral: degeneracy (max k-core) 4; algebraic connectivity 0.832.
Cycles: 137 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.022 / max 0.080; closeness mean 0.39; eigenvector mean 0.11 / max 0.21.
Null-model contrasts: clustering 0.08 vs ER 0.08 (1.1x) and configuration model 0.07 (1.2x); small-world sigma 1.03, omega 0.81. (small n -> wide.)

--- EXAMPLE 2 (Class E) ---
Size & connectivity: 85 nodes, 238 edges, density 0.07, 1 connected component(s).
Degree distribution: mean 5.6, max 11, std 2.2, max/mean 2.0; skewness 0.06, kurtosis -0.42, Gini 0.22; rough power-law exponent ~1.4 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.06, transitivity 0.06; 26 triangles, 94 4-cycles.
Distances (largest component): avg path length 2.75, diameter 6, radius 3.
Mixing & community: degree assortativity -0.05; 6 communities (modularity Q = 0.37).
Cores & spectral: degeneracy (max k-core) 4; algebraic connectivity 0.410.
Cycles: 154 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.021 / max 0.072; closeness mean 0.37; eigenvector mean 0.10 / max 0.24.
Null-model contrasts: clustering 0.06 vs ER 0.07 (0.9x) and configuration model 0.06 (0.9x); small-world sigma 0.81, omega 0.84. (small n -> wide.)

--- EXAMPLE 3 (Class C) ---
Size & connectivity: 64 nodes, 124 edges, density 0.06, 1 connected component(s).
Degree distribution: mean 3.9, max 15, std 3.0, max/mean 3.9; skewness 2.03, kurtosis 3.70, Gini 0.35; rough power-law exponent ~1.5 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.11, transitivity 0.08; 16 triangles, 51 4-cycles.
Distances (largest component): avg path length 2.85, diameter 5, radius 3.
Mixing & community: degree assortativity -0.18; 7 communities (modularity Q = 0.44).
Cores & spectral: degeneracy (max k-core) 2; algebraic connectivity 0.675.
Cycles: 61 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.030 / max 0.310; closeness mean 0.36; eigenvector mean 0.10 / max 0.42.
Null-model contrasts: clustering 0.11 vs ER 0.06 (1.8x) and configuration model 0.11 (1.1x); small-world sigma 1.99, omega 0.85. (small n -> wide.)

--- EXAMPLE 4 (Class C) ---
Size & connectivity: 68 nodes, 132 edges, density 0.06, 1 connected component(s).
Degree distribution: mean 3.9, max 32, std 4.6, max/mean 8.2; skewness 4.16, kurtosis 19.45, Gini 0.40; rough power-law exponent ~1.6 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.17, transitivity 0.05; 17 triangles, 103 4-cycles.
Distances (largest component): avg path length 2.57, diameter 5, radius 3.
Mixing & community: degree assortativity -0.35; 5 communities (modularity Q = 0.40).
Cores & spectral: degeneracy (max k-core) 2; algebraic connectivity 0.678.
Cycles: 65 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.024 / max 0.508; closeness mean 0.40; eigenvector mean 0.10 / max 0.52.
Null-model contrasts: clustering 0.17 vs ER 0.06 (2.9x) and configuration model 0.27 (0.6x); small-world sigma 3.51, omega 0.86. (small n -> wide.)

--- EXAMPLE 5 (Class C) ---
Size & connectivity: 65 nodes, 126 edges, density 0.06, 1 connected component(s).
Degree distribution: mean 3.9, max 21, std 3.6, max/mean 5.4; skewness 2.69, kurtosis 7.58, Gini 0.38; rough power-law exponent ~1.6 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.16, transitivity 0.07; 18 triangles, 73 4-cycles.
Distances (largest component): avg path length 2.74, diameter 5, radius 3.
Mixing & community: degree assortativity -0.32; 7 communities (modularity Q = 0.40).
Cores & spectral: degeneracy (max k-core) 2; algebraic connectivity 0.685.
Cycles: 62 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.028 / max 0.339; closeness mean 0.37; eigenvector mean 0.10 / max 0.40.
Null-model contrasts: clustering 0.16 vs ER 0.06 (2.6x) and configuration model 0.16 (1.0x); small-world sigma 2.89, omega 0.81. (small n -> wide.)

--- EXAMPLE 6 (Class I) ---
Size & connectivity: 78 nodes, 234 edges, density 0.08, 1 connected component(s).
Degree distribution: mean 6.0, max 8, std 0.8, max/mean 1.3; skewness -0.00, kurtosis 0.71, Gini 0.06; rough power-law exponent ~1.4 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.43, transitivity 0.42; 167 triangles, 348 4-cycles.
Distances (largest component): avg path length 3.23, diameter 6, radius 4.
Mixing & community: degree assortativity -0.02; 4 communities (modularity Q = 0.60).
Cores & spectral: degeneracy (max k-core) 5; algebraic connectivity 0.412.
Cycles: 157 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.029 / max 0.141; closeness mean 0.31; eigenvector mean 0.11 / max 0.17.
Null-model contrasts: clustering 0.43 vs ER 0.08 (5.5x) and configuration model 0.06 (7.7x); small-world sigma 4.15, omega 0.04. (small n -> wide.)

--- EXAMPLE 7 (Class I) ---
Size & connectivity: 73 nodes, 219 edges, density 0.08, 1 connected component(s).
Degree distribution: mean 6.0, max 8, std 0.8, max/mean 1.3; skewness 0.53, kurtosis 0.92, Gini 0.06; rough power-law exponent ~1.4 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.47, transitivity 0.46; 170 triangles, 373 4-cycles.
Distances (largest component): avg path length 3.33, diameter 6, radius 4.
Mixing & community: degree assortativity +0.01; 4 communities (modularity Q = 0.59).
Cores & spectral: degeneracy (max k-core) 5; algebraic connectivity 0.400.
Cycles: 147 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.033 / max 0.148; closeness mean 0.30; eigenvector mean 0.11 / max 0.22.
Null-model contrasts: clustering 0.47 vs ER 0.08 (5.6x) and configuration model 0.06 (7.9x); small-world sigma 4.06, omega -0.07. (small n -> wide.)

--- EXAMPLE 8 (Class I) ---
Size & connectivity: 58 nodes, 174 edges, density 0.11, 1 connected component(s).
Degree distribution: mean 6.0, max 8, std 0.7, max/mean 1.3; skewness 0.00, kurtosis 1.29, Gini 0.05; rough power-law exponent ~1.4 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.50, transitivity 0.48; 142 triangles, 324 4-cycles.
Distances (largest component): avg path length 3.21, diameter 6, radius 4.
Mixing & community: degree assortativity -0.05; 4 communities (modularity Q = 0.55).
Cores & spectral: degeneracy (max k-core) 5; algebraic connectivity 0.343.
Cycles: 117 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.039 / max 0.148; closeness mean 0.31; eigenvector mean 0.12 / max 0.27.
Null-model contrasts: clustering 0.50 vs ER 0.11 (4.8x) and configuration model 0.07 (6.8x); small-world sigma 3.36, omega -0.13. (small n -> wide.)

--- EXAMPLE 9 (Class D) ---
Size & connectivity: 64 nodes, 128 edges, density 0.06, 1 connected component(s).
Degree distribution: mean 4.0, max 4, std 0.0, max/mean 1.0; skewness 0.00, kurtosis 0.00, Gini 0.00; rough power-law exponent ~1.5 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.04, transitivity 0.04; 5 triangles, 11 4-cycles.
Distances (largest component): avg path length 3.15, diameter 5, radius 4.
Mixing & community: degree assortativity n/a; 7 communities (modularity Q = 0.46).
Cores & spectral: degeneracy (max k-core) 4; algebraic connectivity 0.727.
Cycles: 65 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.035 / max 0.051; closeness mean 0.32; eigenvector mean 0.12 / max 0.13.
Null-model contrasts: clustering 0.04 vs ER 0.06 (0.6x) and configuration model 0.04 (1.1x); small-world sigma 0.59, omega 0.87. (small n -> wide.)

--- EXAMPLE 10 (Class D) ---
Size & connectivity: 79 nodes, 158 edges, density 0.05, 1 connected component(s).
Degree distribution: mean 4.0, max 4, std 0.0, max/mean 1.0; skewness 0.00, kurtosis 0.00, Gini 0.00; rough power-law exponent ~1.5 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.03, transitivity 0.03; 5 triangles, 8 4-cycles.
Distances (largest component): avg path length 3.33, diameter 6, radius 5.
Mixing & community: degree assortativity n/a; 9 communities (modularity Q = 0.45).
Cores & spectral: degeneracy (max k-core) 4; algebraic connectivity 0.634.
Cycles: 80 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.030 / max 0.045; closeness mean 0.30; eigenvector mean 0.11 / max 0.11.
Null-model contrasts: clustering 0.03 vs ER 0.05 (0.6x) and configuration model 0.03 (1.1x); small-world sigma 0.58, omega 0.88. (small n -> wide.)

--- EXAMPLE 11 (Class D) ---
Size & connectivity: 80 nodes, 160 edges, density 0.05, 1 connected component(s).
Degree distribution: mean 4.0, max 4, std 0.0, max/mean 1.0; skewness 0.00, kurtosis 0.00, Gini 0.00; rough power-law exponent ~1.5 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.03, transitivity 0.03; 4 triangles, 16 4-cycles.
Distances (largest component): avg path length 3.37, diameter 6, radius 4.
Mixing & community: degree assortativity n/a; 7 communities (modularity Q = 0.48).
Cores & spectral: degeneracy (max k-core) 4; algebraic connectivity 0.718.
Cycles: 81 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.030 / max 0.040; closeness mean 0.30; eigenvector mean 0.11 / max 0.11.
Null-model contrasts: clustering 0.03 vs ER 0.05 (0.5x) and configuration model 0.03 (0.9x); small-world sigma 0.46, omega 0.89. (small n -> wide.)

--- EXAMPLE 12 (Class J) ---
Size & connectivity: 49 nodes, 101 edges, density 0.09, 3 connected component(s).
Degree distribution: mean 4.1, max 8, std 1.9, max/mean 1.9; skewness 0.38, kurtosis -0.39, Gini 0.25; rough power-law exponent ~n/a (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.66, transitivity 0.67; 90 triangles, 223 4-cycles.
Distances (largest component): avg path length 5.96, diameter 15, radius 8.
Mixing & community: degree assortativity +0.56; 8 communities (modularity Q = 0.73).
Cores & spectral: degeneracy (max k-core) 5; algebraic connectivity 0.028.
Cycles: 55 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.074 / max 0.340; closeness mean 0.13; eigenvector mean 0.07 / max 0.39.
Null-model contrasts: clustering 0.66 vs ER 0.09 (7.7x) and configuration model 0.08 (8.5x); small-world sigma 3.55, omega -0.84. (small n -> wide.)

--- EXAMPLE 13 (Class J) ---
Size & connectivity: 63 nodes, 146 edges, density 0.07, 5 connected component(s).
Degree distribution: mean 4.6, max 9, std 2.0, max/mean 1.9; skewness -0.07, kurtosis -0.14, Gini 0.23; rough power-law exponent ~n/a (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.72, transitivity 0.71; 153 triangles, 407 4-cycles.
Distances (largest component): avg path length 5.22, diameter 12, radius 6.
Mixing & community: degree assortativity +0.51; 9 communities (modularity Q = 0.75).
Cores & spectral: degeneracy (max k-core) 6; algebraic connectivity 0.033.
Cycles: 88 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.039 / max 0.275; closeness mean 0.13; eigenvector mean 0.05 / max 0.37.
Null-model contrasts: clustering 0.72 vs ER 0.07 (9.6x) and configuration model 0.07 (10.5x); small-world sigma 4.97, omega -0.80. (small n -> wide.)

--- EXAMPLE 14 (Class J) ---
Size & connectivity: 50 nodes, 111 edges, density 0.09, 3 connected component(s).
Degree distribution: mean 4.4, max 10, std 2.2, max/mean 2.3; skewness 0.34, kurtosis -0.51, Gini 0.28; rough power-law exponent ~n/a (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.56, transitivity 0.58; 99 triangles, 254 4-cycles.
Distances (largest component): avg path length 5.69, diameter 14, radius 7.
Mixing & community: degree assortativity +0.61; 8 communities (modularity Q = 0.63).
Cores & spectral: degeneracy (max k-core) 5; algebraic connectivity 0.023.
Cycles: 64 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.086 / max 0.487; closeness mean 0.17; eigenvector mean 0.09 / max 0.37.
Null-model contrasts: clustering 0.56 vs ER 0.09 (6.2x) and configuration model 0.09 (5.9x); small-world sigma 2.86, omega -0.59. (small n -> wide.)

--- EXAMPLE 15 (Class B) ---
Size & connectivity: 84 nodes, 359 edges, density 0.10, 1 connected component(s).
Degree distribution: mean 8.5, max 15, std 2.3, max/mean 1.8; skewness 0.11, kurtosis -0.02, Gini 0.15; rough power-law exponent ~1.4 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.28, transitivity 0.29; 283 triangles, 1505 4-cycles.
Distances (largest component): avg path length 2.64, diameter 5, radius 3.
Mixing & community: degree assortativity +0.05; 4 communities (modularity Q = 0.61).
Cores & spectral: degeneracy (max k-core) 6; algebraic connectivity 0.744.
Cycles: 276 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.020 / max 0.074; closeness mean 0.38; eigenvector mean 0.09 / max 0.26.
Null-model contrasts: clustering 0.28 vs ER 0.10 (2.8x) and configuration model 0.09 (3.0x); small-world sigma 2.16, omega 0.35. (small n -> wide.)

--- EXAMPLE 16 (Class B) ---
Size & connectivity: 80 nodes, 300 edges, density 0.09, 1 connected component(s).
Degree distribution: mean 7.5, max 12, std 2.2, max/mean 1.6; skewness -0.26, kurtosis -0.32, Gini 0.16; rough power-law exponent ~1.4 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.26, transitivity 0.27; 192 triangles, 851 4-cycles.
Distances (largest component): avg path length 2.69, diameter 5, radius 4.
Mixing & community: degree assortativity +0.04; 4 communities (modularity Q = 0.61).
Cores & spectral: degeneracy (max k-core) 5; algebraic connectivity 0.763.
Cycles: 221 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.022 / max 0.079; closeness mean 0.37; eigenvector mean 0.10 / max 0.22.
Null-model contrasts: clustering 0.26 vs ER 0.09 (2.7x) and configuration model 0.08 (3.1x); small-world sigma 2.22, omega 0.40. (small n -> wide.)

--- EXAMPLE 17 (Class B) ---
Size & connectivity: 63 nodes, 233 edges, density 0.12, 1 connected component(s).
Degree distribution: mean 7.4, max 12, std 1.9, max/mean 1.6; skewness -0.25, kurtosis -0.50, Gini 0.15; rough power-law exponent ~1.4 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.28, transitivity 0.27; 143 triangles, 630 4-cycles.
Distances (largest component): avg path length 2.62, diameter 5, radius 3.
Mixing & community: degree assortativity -0.13; 3 communities (modularity Q = 0.57).
Cores & spectral: degeneracy (max k-core) 6; algebraic connectivity 0.524.
Cycles: 171 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.027 / max 0.080; closeness mean 0.38; eigenvector mean 0.12 / max 0.20.
Null-model contrasts: clustering 0.28 vs ER 0.12 (2.3x) and configuration model 0.10 (2.7x); small-world sigma 1.82, omega 0.36. (small n -> wide.)

--- EXAMPLE 18 (Class F) ---
Size & connectivity: 65 nodes, 126 edges, density 0.06, 1 connected component(s).
Degree distribution: mean 3.9, max 19, std 3.0, max/mean 4.9; skewness 2.76, kurtosis 9.46, Gini 0.34; rough power-law exponent ~1.5 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.46, transitivity 0.19; 42 triangles, 52 4-cycles.
Distances (largest component): avg path length 3.12, diameter 6, radius 4.
Mixing & community: degree assortativity -0.23; 7 communities (modularity Q = 0.55).
Cores & spectral: degeneracy (max k-core) 2; algebraic connectivity 0.379.
Cycles: 62 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.034 / max 0.348; closeness mean 0.33; eigenvector mean 0.10 / max 0.46.
Null-model contrasts: clustering 0.46 vs ER 0.06 (7.5x) and configuration model 0.11 (4.3x); small-world sigma 7.45, omega 0.05. (small n -> wide.)

--- EXAMPLE 19 (Class F) ---
Size & connectivity: 55 nodes, 106 edges, density 0.07, 1 connected component(s).
Degree distribution: mean 3.9, max 15, std 2.9, max/mean 3.9; skewness 2.32, kurtosis 5.39, Gini 0.33; rough power-law exponent ~1.5 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.23, transitivity 0.14; 25 triangles, 43 4-cycles.
Distances (largest component): avg path length 2.81, diameter 5, radius 3.
Mixing & community: degree assortativity -0.13; 7 communities (modularity Q = 0.44).
Cores & spectral: degeneracy (max k-core) 2; algebraic connectivity 0.582.
Cycles: 52 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.034 / max 0.337; closeness mean 0.36; eigenvector mean 0.11 / max 0.42.
Null-model contrasts: clustering 0.23 vs ER 0.07 (3.2x) and configuration model 0.12 (2.0x); small-world sigma 3.42, omega 0.58. (small n -> wide.)

--- EXAMPLE 20 (Class F) ---
Size & connectivity: 45 nodes, 86 edges, density 0.09, 1 connected component(s).
Degree distribution: mean 3.8, max 16, std 3.3, max/mean 4.2; skewness 2.35, kurtosis 4.77, Gini 0.37; rough power-law exponent ~1.6 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.45, transitivity 0.17; 28 triangles, 51 4-cycles.
Distances (largest component): avg path length 2.58, diameter 5, radius 3.
Mixing & community: degree assortativity -0.25; 5 communities (modularity Q = 0.45).
Cores & spectral: degeneracy (max k-core) 2; algebraic connectivity 0.561.
Cycles: 42 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.037 / max 0.391; closeness mean 0.40; eigenvector mean 0.12 / max 0.44.
Null-model contrasts: clustering 0.45 vs ER 0.09 (5.1x) and configuration model 0.19 (2.3x); small-world sigma 5.65, omega 0.18. (small n -> wide.)

--- EXAMPLE 21 (Class G) ---
Size & connectivity: 72 nodes, 127 edges, density 0.05, 1 connected component(s).
Degree distribution: mean 3.5, max 4, std 0.6, max/mean 1.1; skewness -0.88, kurtosis -0.23, Gini 0.08; rough power-law exponent ~1.5 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.00, transitivity 0.00; 0 triangles, 56 4-cycles.
Distances (largest component): avg path length 5.67, diameter 15, radius 8.
Mixing & community: degree assortativity +0.55; 6 communities (modularity Q = 0.61).
Cores & spectral: degeneracy (max k-core) 2; algebraic connectivity 0.121.
Cycles: 56 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.067 / max 0.148; closeness mean 0.18; eigenvector mean 0.10 / max 0.21.
Null-model contrasts: clustering 0.00 vs ER 0.05 (0.0x) and configuration model 0.03 (0.0x); small-world sigma 0.00, omega 0.60. (small n -> wide.)

--- EXAMPLE 22 (Class G) ---
Size & connectivity: 49 nodes, 84 edges, density 0.07, 1 connected component(s).
Degree distribution: mean 3.4, max 4, std 0.6, max/mean 1.2; skewness -0.67, kurtosis -0.55, Gini 0.09; rough power-law exponent ~1.5 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.00, transitivity 0.00; 0 triangles, 36 4-cycles.
Distances (largest component): avg path length 4.67, diameter 12, radius 6.
Mixing & community: degree assortativity +0.51; 5 communities (modularity Q = 0.58).
Cores & spectral: degeneracy (max k-core) 2; algebraic connectivity 0.198.
Cycles: 36 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.078 / max 0.178; closeness mean 0.22; eigenvector mean 0.13 / max 0.25.
Null-model contrasts: clustering 0.00 vs ER 0.07 (0.0x) and configuration model 0.04 (0.0x); small-world sigma 0.00, omega 0.68. (small n -> wide.)

--- EXAMPLE 23 (Class G) ---
Size & connectivity: 72 nodes, 127 edges, density 0.05, 1 connected component(s).
Degree distribution: mean 3.5, max 4, std 0.6, max/mean 1.1; skewness -0.88, kurtosis -0.23, Gini 0.08; rough power-law exponent ~1.5 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.00, transitivity 0.00; 0 triangles, 56 4-cycles.
Distances (largest component): avg path length 5.67, diameter 15, radius 8.
Mixing & community: degree assortativity +0.55; 6 communities (modularity Q = 0.61).
Cores & spectral: degeneracy (max k-core) 2; algebraic connectivity 0.121.
Cycles: 56 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.067 / max 0.148; closeness mean 0.18; eigenvector mean 0.10 / max 0.21.
Null-model contrasts: clustering 0.00 vs ER 0.05 (0.0x) and configuration model 0.03 (0.0x); small-world sigma 0.00, omega 0.60. (small n -> wide.)

--- EXAMPLE 24 (Class A) ---
Size & connectivity: 50 nodes, 224 edges, density 0.18, 1 connected component(s).
Degree distribution: mean 9.0, max 11, std 0.7, max/mean 1.2; skewness 0.04, kurtosis 1.78, Gini 0.03; rough power-law exponent ~1.3 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.87, transitivity 0.86; 516 triangles, 2578 4-cycles.
Distances (largest component): avg path length 2.90, diameter 6, radius 3.
Mixing & community: degree assortativity -0.07; 5 communities (modularity Q = 0.76).
Cores & spectral: degeneracy (max k-core) 8; algebraic connectivity 0.170.
Cycles: 175 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.040 / max 0.241; closeness mean 0.35; eigenvector mean 0.14 / max 0.21.
Null-model contrasts: clustering 0.87 vs ER 0.18 (4.8x) and configuration model 0.14 (6.1x); small-world sigma 2.94, omega -0.71. (small n -> wide.)

--- EXAMPLE 25 (Class A) ---
Size & connectivity: 60 nodes, 268 edges, density 0.15, 1 connected component(s).
Degree distribution: mean 8.9, max 11, std 1.0, max/mean 1.2; skewness -0.63, kurtosis 0.43, Gini 0.06; rough power-law exponent ~1.3 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.82, transitivity 0.80; 578 triangles, 2831 4-cycles.
Distances (largest component): avg path length 2.95, diameter 6, radius 4.
Mixing & community: degree assortativity +0.08; 6 communities (modularity Q = 0.77).
Cores & spectral: degeneracy (max k-core) 9; algebraic connectivity 0.288.
Cycles: 209 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.034 / max 0.216; closeness mean 0.34; eigenvector mean 0.11 / max 0.24.
Null-model contrasts: clustering 0.82 vs ER 0.15 (5.4x) and configuration model 0.12 (6.8x); small-world sigma 3.43, omega -0.62. (small n -> wide.)

--- EXAMPLE 26 (Class A) ---
Size & connectivity: 36 nodes, 90 edges, density 0.14, 1 connected component(s).
Degree distribution: mean 5.0, max 7, std 0.9, max/mean 1.4; skewness 0.73, kurtosis -0.06, Gini 0.09; rough power-law exponent ~1.4 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.66, transitivity 0.62; 77 triangles, 149 4-cycles.
Distances (largest component): avg path length 3.06, diameter 6, radius 4.
Mixing & community: degree assortativity -0.17; 6 communities (modularity Q = 0.70).
Cores & spectral: degeneracy (max k-core) 4; algebraic connectivity 0.206.
Cycles: 55 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.061 / max 0.252; closeness mean 0.33; eigenvector mean 0.15 / max 0.29.
Null-model contrasts: clustering 0.66 vs ER 0.14 (4.7x) and configuration model 0.10 (6.9x); small-world sigma 3.38, omega -0.46. (small n -> wide.)

--- EXAMPLE 27 (Class H) ---
Size & connectivity: 75 nodes, 74 edges, density 0.03, 1 connected component(s).
Degree distribution: mean 2.0, max 4, std 0.9, max/mean 2.0; skewness 0.29, kurtosis -1.14, Gini 0.24; rough power-law exponent ~1.8 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.00, transitivity 0.00; 0 triangles, 0 4-cycles.
Distances (largest component): avg path length 8.34, diameter 20, radius 10.
Mixing & community: degree assortativity -0.13; 9 communities (modularity Q = 0.77).
Cores & spectral: degeneracy (max k-core) 1; algebraic connectivity 0.013.
Cycles: 0 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.101 / max 0.672; closeness mean 0.13; eigenvector mean 0.07 / max 0.45.
Null-model contrasts: clustering 0.00 vs ER 0.03 (0.0x) and configuration model 0.01 (0.0x); small-world sigma 0.00, omega 0.76. (small n -> wide.)

--- EXAMPLE 28 (Class H) ---
Size & connectivity: 48 nodes, 47 edges, density 0.04, 1 connected component(s).
Degree distribution: mean 2.0, max 5, std 0.9, max/mean 2.6; skewness 0.85, kurtosis 0.58, Gini 0.25; rough power-law exponent ~1.8 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.00, transitivity 0.00; 0 triangles, 0 4-cycles.
Distances (largest component): avg path length 7.79, diameter 17, radius 9.
Mixing & community: degree assortativity -0.30; 8 communities (modularity Q = 0.72).
Cores & spectral: degeneracy (max k-core) 1; algebraic connectivity 0.013.
Cycles: 0 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.148 / max 0.660; closeness mean 0.13; eigenvector mean 0.09 / max 0.55.
Null-model contrasts: clustering 0.00 vs ER 0.04 (0.0x) and configuration model 0.02 (0.0x); small-world sigma 0.00, omega 0.74. (small n -> wide.)

--- EXAMPLE 29 (Class H) ---
Size & connectivity: 67 nodes, 66 edges, density 0.03, 1 connected component(s).
Degree distribution: mean 2.0, max 5, std 1.0, max/mean 2.5; skewness 0.92, kurtosis 0.32, Gini 0.26; rough power-law exponent ~1.8 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.00, transitivity 0.00; 0 triangles, 0 4-cycles.
Distances (largest component): avg path length 10.47, diameter 28, radius 14.
Mixing & community: degree assortativity -0.44; 8 communities (modularity Q = 0.76).
Cores & spectral: degeneracy (max k-core) 1; algebraic connectivity 0.007.
Cycles: 0 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.146 / max 0.643; closeness mean 0.10; eigenvector mean 0.07 / max 0.47.
Null-model contrasts: clustering 0.00 vs ER 0.03 (0.0x) and configuration model 0.02 (0.0x); small-world sigma 0.00, omega 0.59. (small n -> wide.)

Now classify these 50 networks. Output exactly one line per query as '<id> <LETTER>'.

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

--- QUERY 1 ---
Size & connectivity: 54 nodes, 108 edges, density 0.08, 1 connected component(s).
Degree distribution: mean 4.0, max 4, std 0.0, max/mean 1.0; skewness 0.00, kurtosis 0.00, Gini 0.00; rough power-law exponent ~1.5 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.06, transitivity 0.06; 6 triangles, 11 4-cycles.
Distances (largest component): avg path length 3.03, diameter 5, radius 4.
Mixing & community: degree assortativity n/a; 8 communities (modularity Q = 0.44).
Cores & spectral: degeneracy (max k-core) 4; algebraic connectivity 0.696.
Cycles: 55 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.039 / max 0.059; closeness mean 0.33; eigenvector mean 0.14 / max 0.14.
Null-model contrasts: clustering 0.06 vs ER 0.08 (0.7x) and configuration model 0.04 (1.3x); small-world sigma 0.70, omega 0.84. (small n -> wide.)

--- QUERY 2 ---
Size & connectivity: 63 nodes, 110 edges, density 0.06, 1 connected component(s).
Degree distribution: mean 3.5, max 4, std 0.6, max/mean 1.1; skewness -0.79, kurtosis -0.37, Gini 0.09; rough power-law exponent ~1.5 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.00, transitivity 0.00; 0 triangles, 48 4-cycles.
Distances (largest component): avg path length 5.33, diameter 14, radius 7.
Mixing & community: degree assortativity +0.53; 6 communities (modularity Q = 0.60).
Cores & spectral: degeneracy (max k-core) 2; algebraic connectivity 0.121.
Cycles: 48 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.071 / max 0.160; closeness mean 0.19; eigenvector mean 0.11 / max 0.22.
Null-model contrasts: clustering 0.00 vs ER 0.06 (0.0x) and configuration model 0.03 (0.0x); small-world sigma 0.00, omega 0.62. (small n -> wide.)

--- QUERY 3 ---
Size & connectivity: 59 nodes, 139 edges, density 0.08, 1 connected component(s).
Degree distribution: mean 4.7, max 10, std 2.2, max/mean 2.1; skewness 0.43, kurtosis -0.72, Gini 0.26; rough power-law exponent ~1.5 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.04, transitivity 0.05; 11 triangles, 76 4-cycles.
Distances (largest component): avg path length 2.75, diameter 5, radius 3.
Mixing & community: degree assortativity -0.08; 5 communities (modularity Q = 0.39).
Cores & spectral: degeneracy (max k-core) 3; algebraic connectivity 0.649.
Cycles: 81 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.031 / max 0.121; closeness mean 0.37; eigenvector mean 0.11 / max 0.23.
Null-model contrasts: clustering 0.04 vs ER 0.08 (0.5x) and configuration model 0.08 (0.5x); small-world sigma 0.52, omega 0.88. (small n -> wide.)

--- QUERY 4 ---
Size & connectivity: 60 nodes, 116 edges, density 0.07, 1 connected component(s).
Degree distribution: mean 3.9, max 21, std 3.5, max/mean 5.4; skewness 3.52, kurtosis 13.61, Gini 0.35; rough power-law exponent ~1.5 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.19, transitivity 0.06; 15 triangles, 44 4-cycles.
Distances (largest component): avg path length 2.66, diameter 5, radius 3.
Mixing & community: degree assortativity -0.27; 8 communities (modularity Q = 0.40).
Cores & spectral: degeneracy (max k-core) 2; algebraic connectivity 0.685.
Cycles: 57 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.029 / max 0.379; closeness mean 0.38; eigenvector mean 0.10 / max 0.46.
Null-model contrasts: clustering 0.19 vs ER 0.07 (2.8x) and configuration model 0.16 (1.2x); small-world sigma 3.23, omega 0.76. (small n -> wide.)

--- QUERY 5 ---
Size & connectivity: 55 nodes, 106 edges, density 0.07, 1 connected component(s).
Degree distribution: mean 3.9, max 18, std 3.6, max/mean 4.7; skewness 2.76, kurtosis 7.29, Gini 0.37; rough power-law exponent ~1.6 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.49, transitivity 0.16; 34 triangles, 55 4-cycles.
Distances (largest component): avg path length 2.67, diameter 5, radius 3.
Mixing & community: degree assortativity -0.29; 5 communities (modularity Q = 0.50).
Cores & spectral: degeneracy (max k-core) 2; algebraic connectivity 0.493.
Cycles: 52 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.031 / max 0.330; closeness mean 0.38; eigenvector mean 0.11 / max 0.44.
Null-model contrasts: clustering 0.49 vs ER 0.07 (6.9x) and configuration model 0.18 (2.7x); small-world sigma 7.68, omega 0.10. (small n -> wide.)

--- QUERY 6 ---
Size & connectivity: 48 nodes, 96 edges, density 0.09, 1 connected component(s).
Degree distribution: mean 4.0, max 4, std 0.0, max/mean 1.0; skewness 0.00, kurtosis 0.00, Gini 0.00; rough power-law exponent ~1.5 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.06, transitivity 0.06; 6 triangles, 7 4-cycles.
Distances (largest component): avg path length 2.87, diameter 5, radius 4.
Mixing & community: degree assortativity n/a; 6 communities (modularity Q = 0.42).
Cores & spectral: degeneracy (max k-core) 4; algebraic connectivity 0.750.
Cycles: 49 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.041 / max 0.059; closeness mean 0.35; eigenvector mean 0.14 / max 0.14.
Null-model contrasts: clustering 0.06 vs ER 0.09 (0.7x) and configuration model 0.05 (1.3x); small-world sigma 0.72, omega 0.85. (small n -> wide.)

--- QUERY 7 ---
Size & connectivity: 80 nodes, 299 edges, density 0.09, 1 connected component(s).
Degree distribution: mean 7.5, max 15, std 2.5, max/mean 2.0; skewness 0.28, kurtosis 0.57, Gini 0.19; rough power-law exponent ~1.4 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.26, transitivity 0.25; 185 triangles, 828 4-cycles.
Distances (largest component): avg path length 2.69, diameter 6, radius 3.
Mixing & community: degree assortativity -0.05; 4 communities (modularity Q = 0.61).
Cores & spectral: degeneracy (max k-core) 5; algebraic connectivity 0.674.
Cycles: 220 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.022 / max 0.102; closeness mean 0.38; eigenvector mean 0.10 / max 0.23.
Null-model contrasts: clustering 0.26 vs ER 0.09 (2.7x) and configuration model 0.09 (2.9x); small-world sigma 2.21, omega 0.40. (small n -> wide.)

--- QUERY 8 ---
Size & connectivity: 42 nodes, 126 edges, density 0.15, 1 connected component(s).
Degree distribution: mean 6.0, max 7, std 0.7, max/mean 1.2; skewness -0.75, kurtosis 0.99, Gini 0.06; rough power-law exponent ~1.4 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.74, transitivity 0.72; 154 triangles, 419 4-cycles.
Distances (largest component): avg path length 3.10, diameter 6, radius 4.
Mixing & community: degree assortativity +0.00; 6 communities (modularity Q = 0.72).
Cores & spectral: degeneracy (max k-core) 6; algebraic connectivity 0.212.
Cycles: 85 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.053 / max 0.244; closeness mean 0.33; eigenvector mean 0.14 / max 0.30.
Null-model contrasts: clustering 0.74 vs ER 0.15 (5.1x) and configuration model 0.10 (7.3x); small-world sigma 3.42, omega -0.57. (small n -> wide.)

--- QUERY 9 ---
Size & connectivity: 51 nodes, 98 edges, density 0.08, 1 connected component(s).
Degree distribution: mean 3.8, max 19, std 3.1, max/mean 4.9; skewness 2.92, kurtosis 10.20, Gini 0.34; rough power-law exponent ~1.5 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.15, transitivity 0.12; 20 triangles, 49 4-cycles.
Distances (largest component): avg path length 2.74, diameter 5, radius 3.
Mixing & community: degree assortativity -0.15; 6 communities (modularity Q = 0.38).
Cores & spectral: degeneracy (max k-core) 2; algebraic connectivity 0.621.
Cycles: 48 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.035 / max 0.439; closeness mean 0.37; eigenvector mean 0.11 / max 0.53.
Null-model contrasts: clustering 0.15 vs ER 0.08 (1.9x) and configuration model 0.14 (1.0x); small-world sigma 2.03, omega 0.77. (small n -> wide.)

--- QUERY 10 ---
Size & connectivity: 80 nodes, 197 edges, density 0.06, 1 connected component(s).
Degree distribution: mean 4.9, max 15, std 2.4, max/mean 3.0; skewness 1.31, kurtosis 2.78, Gini 0.26; rough power-law exponent ~1.5 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.08, transitivity 0.08; 26 triangles, 81 4-cycles.
Distances (largest component): avg path length 2.87, diameter 6, radius 3.
Mixing & community: degree assortativity +0.02; 7 communities (modularity Q = 0.39).
Cores & spectral: degeneracy (max k-core) 3; algebraic connectivity 0.723.
Cycles: 118 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.024 / max 0.141; closeness mean 0.35; eigenvector mean 0.09 / max 0.34.
Null-model contrasts: clustering 0.08 vs ER 0.06 (1.2x) and configuration model 0.07 (1.2x); small-world sigma 1.16, omega 0.82. (small n -> wide.)

--- QUERY 11 ---
Size & connectivity: 32 nodes, 111 edges, density 0.22, 1 connected component(s).
Degree distribution: mean 6.9, max 8, std 0.6, max/mean 1.2; skewness 0.03, kurtosis -0.33, Gini 0.04; rough power-law exponent ~1.4 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.82, transitivity 0.80; 178 triangles, 616 4-cycles.
Distances (largest component): avg path length 2.48, diameter 5, radius 3.
Mixing & community: degree assortativity -0.00; 4 communities (modularity Q = 0.69).
Cores & spectral: degeneracy (max k-core) 6; algebraic connectivity 0.367.
Cycles: 80 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.049 / max 0.277; closeness mean 0.41; eigenvector mean 0.16 / max 0.28.
Null-model contrasts: clustering 0.82 vs ER 0.22 (3.6x) and configuration model 0.16 (5.0x); small-world sigma 2.63, omega -0.59. (small n -> wide.)

--- QUERY 12 ---
Size & connectivity: 42 nodes, 105 edges, density 0.12, 1 connected component(s).
Degree distribution: mean 5.0, max 6, std 0.6, max/mean 1.2; skewness 0.00, kurtosis -0.37, Gini 0.06; rough power-law exponent ~1.4 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.69, transitivity 0.67; 95 triangles, 185 4-cycles.
Distances (largest component): avg path length 3.53, diameter 7, radius 5.
Mixing & community: degree assortativity -0.12; 7 communities (modularity Q = 0.73).
Cores & spectral: degeneracy (max k-core) 4; algebraic connectivity 0.200.
Cycles: 64 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.063 / max 0.193; closeness mean 0.29; eigenvector mean 0.14 / max 0.28.
Null-model contrasts: clustering 0.69 vs ER 0.12 (5.7x) and configuration model 0.08 (8.7x); small-world sigma 3.72, omega -0.57. (small n -> wide.)

--- QUERY 13 ---
Size & connectivity: 60 nodes, 116 edges, density 0.07, 1 connected component(s).
Degree distribution: mean 3.9, max 23, std 3.5, max/mean 5.9; skewness 3.37, kurtosis 13.34, Gini 0.36; rough power-law exponent ~1.5 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.20, transitivity 0.08; 20 triangles, 62 4-cycles.
Distances (largest component): avg path length 2.68, diameter 5, radius 3.
Mixing & community: degree assortativity -0.22; 6 communities (modularity Q = 0.42).
Cores & spectral: degeneracy (max k-core) 2; algebraic connectivity 0.665.
Cycles: 57 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.029 / max 0.438; closeness mean 0.38; eigenvector mean 0.10 / max 0.52.
Null-model contrasts: clustering 0.20 vs ER 0.07 (3.0x) and configuration model 0.16 (1.2x); small-world sigma 3.44, omega 0.72. (small n -> wide.)

--- QUERY 14 ---
Size & connectivity: 60 nodes, 116 edges, density 0.07, 1 connected component(s).
Degree distribution: mean 3.9, max 20, std 3.6, max/mean 5.2; skewness 2.72, kurtosis 7.69, Gini 0.37; rough power-law exponent ~1.6 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.52, transitivity 0.17; 41 triangles, 61 4-cycles.
Distances (largest component): avg path length 2.78, diameter 5, radius 3.
Mixing & community: degree assortativity -0.26; 6 communities (modularity Q = 0.45).
Cores & spectral: degeneracy (max k-core) 2; algebraic connectivity 0.488.
Cycles: 57 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.031 / max 0.460; closeness mean 0.37; eigenvector mean 0.10 / max 0.49.
Null-model contrasts: clustering 0.52 vs ER 0.07 (7.9x) and configuration model 0.16 (3.2x); small-world sigma 8.66, omega 0.02. (small n -> wide.)

--- QUERY 15 ---
Size & connectivity: 47 nodes, 121 edges, density 0.11, 1 connected component(s).
Degree distribution: mean 5.1, max 11, std 2.2, max/mean 2.1; skewness 0.72, kurtosis 0.28, Gini 0.24; rough power-law exponent ~1.4 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.13, transitivity 0.12; 25 triangles, 92 4-cycles.
Distances (largest component): avg path length 2.49, diameter 5, radius 3.
Mixing & community: degree assortativity +0.05; 6 communities (modularity Q = 0.36).
Cores & spectral: degeneracy (max k-core) 3; algebraic connectivity 0.740.
Cycles: 75 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.033 / max 0.107; closeness mean 0.41; eigenvector mean 0.13 / max 0.34.
Null-model contrasts: clustering 0.13 vs ER 0.11 (1.1x) and configuration model 0.11 (1.2x); small-world sigma 1.08, omega 0.72. (small n -> wide.)

--- QUERY 16 ---
Size & connectivity: 82 nodes, 81 edges, density 0.02, 1 connected component(s).
Degree distribution: mean 2.0, max 7, std 1.1, max/mean 3.5; skewness 1.84, kurtosis 5.17, Gini 0.27; rough power-law exponent ~1.8 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.00, transitivity 0.00; 0 triangles, 0 4-cycles.
Distances (largest component): avg path length 10.12, diameter 26, radius 13.
Mixing & community: degree assortativity -0.23; 9 communities (modularity Q = 0.79).
Cores & spectral: degeneracy (max k-core) 1; algebraic connectivity 0.005.
Cycles: 0 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.114 / max 0.730; closeness mean 0.10; eigenvector mean 0.06 / max 0.46.
Null-model contrasts: clustering 0.00 vs ER 0.02 (0.0x) and configuration model 0.02 (0.0x); small-world sigma 0.00, omega 0.64. (small n -> wide.)

--- QUERY 17 ---
Size & connectivity: 72 nodes, 352 edges, density 0.14, 1 connected component(s).
Degree distribution: mean 9.8, max 16, std 2.1, max/mean 1.6; skewness 0.38, kurtosis -0.05, Gini 0.12; rough power-law exponent ~1.3 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.29, transitivity 0.29; 315 triangles, 1946 4-cycles.
Distances (largest component): avg path length 2.37, diameter 4, radius 3.
Mixing & community: degree assortativity +0.04; 3 communities (modularity Q = 0.57).
Cores & spectral: degeneracy (max k-core) 7; algebraic connectivity 0.946.
Cycles: 281 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.020 / max 0.082; closeness mean 0.42; eigenvector mean 0.11 / max 0.21.
Null-model contrasts: clustering 0.29 vs ER 0.14 (2.1x) and configuration model 0.12 (2.4x); small-world sigma 1.69, omega 0.35. (small n -> wide.)

--- QUERY 18 ---
Size & connectivity: 84 nodes, 164 edges, density 0.05, 1 connected component(s).
Degree distribution: mean 3.9, max 20, std 3.4, max/mean 5.1; skewness 3.06, kurtosis 9.91, Gini 0.35; rough power-law exponent ~1.5 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.38, transitivity 0.15; 48 triangles, 75 4-cycles.
Distances (largest component): avg path length 3.13, diameter 6, radius 4.
Mixing & community: degree assortativity -0.17; 7 communities (modularity Q = 0.54).
Cores & spectral: degeneracy (max k-core) 2; algebraic connectivity 0.398.
Cycles: 81 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.026 / max 0.351; closeness mean 0.33; eigenvector mean 0.08 / max 0.45.
Null-model contrasts: clustering 0.38 vs ER 0.05 (8.1x) and configuration model 0.10 (3.6x); small-world sigma 8.42, omega 0.26. (small n -> wide.)

--- QUERY 19 ---
Size & connectivity: 85 nodes, 255 edges, density 0.07, 1 connected component(s).
Degree distribution: mean 6.0, max 8, std 0.8, max/mean 1.3; skewness 0.00, kurtosis 0.28, Gini 0.07; rough power-law exponent ~1.4 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.43, transitivity 0.41; 177 triangles, 374 4-cycles.
Distances (largest component): avg path length 3.32, diameter 6, radius 4.
Mixing & community: degree assortativity -0.01; 5 communities (modularity Q = 0.61).
Cores & spectral: degeneracy (max k-core) 4; algebraic connectivity 0.421.
Cycles: 171 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.028 / max 0.122; closeness mean 0.30; eigenvector mean 0.11 / max 0.18.
Null-model contrasts: clustering 0.43 vs ER 0.07 (6.1x) and configuration model 0.05 (8.4x); small-world sigma 4.52, omega 0.03. (small n -> wide.)

--- QUERY 20 ---
Size & connectivity: 65 nodes, 152 edges, density 0.07, 2 connected component(s).
Degree distribution: mean 4.7, max 11, std 2.1, max/mean 2.4; skewness 0.56, kurtosis 0.70, Gini 0.25; rough power-law exponent ~n/a (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.06, transitivity 0.07; 17 triangles, 56 4-cycles.
Distances (largest component): avg path length 2.77, diameter 6, radius 4.
Mixing & community: degree assortativity -0.06; 6 communities (modularity Q = 0.40).
Cores & spectral: degeneracy (max k-core) 3; algebraic connectivity 0.653.
Cycles: 89 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.027 / max 0.133; closeness mean 0.35; eigenvector mean 0.11 / max 0.29.
Null-model contrasts: clustering 0.06 vs ER 0.07 (0.8x) and configuration model 0.07 (0.8x); small-world sigma 0.76, omega 0.87. (small n -> wide.)

--- QUERY 21 ---
Size & connectivity: 72 nodes, 216 edges, density 0.08, 1 connected component(s).
Degree distribution: mean 6.0, max 7, std 0.7, max/mean 1.2; skewness 0.00, kurtosis -0.88, Gini 0.06; rough power-law exponent ~1.4 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.48, transitivity 0.46; 170 triangles, 366 4-cycles.
Distances (largest component): avg path length 3.37, diameter 7, radius 4.
Mixing & community: degree assortativity +0.03; 4 communities (modularity Q = 0.57).
Cores & spectral: degeneracy (max k-core) 5; algebraic connectivity 0.311.
Cycles: 145 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.034 / max 0.128; closeness mean 0.30; eigenvector mean 0.11 / max 0.20.
Null-model contrasts: clustering 0.48 vs ER 0.08 (5.7x) and configuration model 0.06 (8.0x); small-world sigma 4.01, omega -0.09. (small n -> wide.)

--- QUERY 22 ---
Size & connectivity: 53 nodes, 108 edges, density 0.08, 3 connected component(s).
Degree distribution: mean 4.1, max 7, std 1.8, max/mean 1.7; skewness -0.36, kurtosis -0.69, Gini 0.24; rough power-law exponent ~n/a (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.59, transitivity 0.62; 86 triangles, 165 4-cycles.
Distances (largest component): avg path length 4.82, diameter 12, radius 6.
Mixing & community: degree assortativity +0.37; 7 communities (modularity Q = 0.73).
Cores & spectral: degeneracy (max k-core) 4; algebraic connectivity 0.047.
Cycles: 58 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.049 / max 0.438; closeness mean 0.16; eigenvector mean 0.08 / max 0.37.
Null-model contrasts: clustering 0.59 vs ER 0.08 (7.6x) and configuration model 0.07 (8.6x); small-world sigma 4.44, omega -0.59. (small n -> wide.)

--- QUERY 23 ---
Size & connectivity: 71 nodes, 213 edges, density 0.09, 1 connected component(s).
Degree distribution: mean 6.0, max 7, std 0.6, max/mean 1.2; skewness -0.38, kurtosis 0.99, Gini 0.05; rough power-law exponent ~1.4 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.48, transitivity 0.47; 170 triangles, 372 4-cycles.
Distances (largest component): avg path length 3.46, diameter 8, radius 5.
Mixing & community: degree assortativity -0.11; 4 communities (modularity Q = 0.59).
Cores & spectral: degeneracy (max k-core) 5; algebraic connectivity 0.296.
Cycles: 143 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.036 / max 0.135; closeness mean 0.29; eigenvector mean 0.11 / max 0.19.
Null-model contrasts: clustering 0.48 vs ER 0.09 (5.6x) and configuration model 0.06 (8.0x); small-world sigma 3.86, omega -0.11. (small n -> wide.)

--- QUERY 24 ---
Size & connectivity: 81 nodes, 144 edges, density 0.04, 1 connected component(s).
Degree distribution: mean 3.6, max 4, std 0.6, max/mean 1.1; skewness -0.94, kurtosis -0.11, Gini 0.08; rough power-law exponent ~1.5 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.00, transitivity 0.00; 0 triangles, 64 4-cycles.
Distances (largest component): avg path length 6.00, diameter 16, radius 8.
Mixing & community: degree assortativity +0.56; 7 communities (modularity Q = 0.63).
Cores & spectral: degeneracy (max k-core) 2; algebraic connectivity 0.121.
Cycles: 64 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.063 / max 0.142; closeness mean 0.17; eigenvector mean 0.10 / max 0.20.
Null-model contrasts: clustering 0.00 vs ER 0.04 (0.0x) and configuration model 0.02 (0.0x); small-world sigma 0.00, omega 0.58. (small n -> wide.)

--- QUERY 25 ---
Size & connectivity: 75 nodes, 146 edges, density 0.05, 1 connected component(s).
Degree distribution: mean 3.9, max 16, std 2.9, max/mean 4.1; skewness 2.36, kurtosis 6.02, Gini 0.34; rough power-law exponent ~1.5 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.33, transitivity 0.15; 38 triangles, 48 4-cycles.
Distances (largest component): avg path length 3.06, diameter 6, radius 3.
Mixing & community: degree assortativity -0.11; 7 communities (modularity Q = 0.50).
Cores & spectral: degeneracy (max k-core) 2; algebraic connectivity 0.520.
Cycles: 72 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.028 / max 0.351; closeness mean 0.33; eigenvector mean 0.09 / max 0.42.
Null-model contrasts: clustering 0.33 vs ER 0.05 (6.3x) and configuration model 0.09 (3.7x); small-world sigma 6.53, omega 0.36. (small n -> wide.)

--- QUERY 26 ---
Size & connectivity: 69 nodes, 207 edges, density 0.09, 1 connected component(s).
Degree distribution: mean 6.0, max 8, std 0.8, max/mean 1.3; skewness 0.00, kurtosis -0.24, Gini 0.07; rough power-law exponent ~1.4 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.44, transitivity 0.42; 149 triangles, 313 4-cycles.
Distances (largest component): avg path length 3.21, diameter 7, radius 4.
Mixing & community: degree assortativity -0.03; 5 communities (modularity Q = 0.57).
Cores & spectral: degeneracy (max k-core) 5; algebraic connectivity 0.405.
Cycles: 139 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.033 / max 0.108; closeness mean 0.32; eigenvector mean 0.12 / max 0.19.
Null-model contrasts: clustering 0.44 vs ER 0.09 (5.0x) and configuration model 0.06 (7.0x); small-world sigma 3.67, omega 0.00. (small n -> wide.)

--- QUERY 27 ---
Size & connectivity: 47 nodes, 90 edges, density 0.08, 1 connected component(s).
Degree distribution: mean 3.8, max 16, std 3.1, max/mean 4.2; skewness 2.72, kurtosis 7.53, Gini 0.34; rough power-law exponent ~1.5 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.40, transitivity 0.17; 27 triangles, 48 4-cycles.
Distances (largest component): avg path length 2.70, diameter 5, radius 3.
Mixing & community: degree assortativity -0.20; 6 communities (modularity Q = 0.47).
Cores & spectral: degeneracy (max k-core) 2; algebraic connectivity 0.535.
Cycles: 44 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.038 / max 0.394; closeness mean 0.38; eigenvector mean 0.12 / max 0.45.
Null-model contrasts: clustering 0.40 vs ER 0.08 (4.9x) and configuration model 0.16 (2.5x); small-world sigma 5.16, omega 0.23. (small n -> wide.)

--- QUERY 28 ---
Size & connectivity: 80 nodes, 79 edges, density 0.03, 1 connected component(s).
Degree distribution: mean 2.0, max 6, std 1.0, max/mean 3.0; skewness 1.24, kurtosis 2.02, Gini 0.27; rough power-law exponent ~1.8 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.00, transitivity 0.00; 0 triangles, 0 4-cycles.
Distances (largest component): avg path length 9.80, diameter 23, radius 12.
Mixing & community: degree assortativity -0.25; 9 communities (modularity Q = 0.78).
Cores & spectral: degeneracy (max k-core) 1; algebraic connectivity 0.006.
Cycles: 0 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.113 / max 0.620; closeness mean 0.11; eigenvector mean 0.05 / max 0.59.
Null-model contrasts: clustering 0.00 vs ER 0.03 (0.0x) and configuration model 0.01 (0.0x); small-world sigma 0.00, omega 0.66. (small n -> wide.)

--- QUERY 29 ---
Size & connectivity: 69 nodes, 207 edges, density 0.09, 1 connected component(s).
Degree distribution: mean 6.0, max 7, std 0.7, max/mean 1.2; skewness -0.69, kurtosis 0.83, Gini 0.06; rough power-law exponent ~1.4 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.48, transitivity 0.46; 163 triangles, 352 4-cycles.
Distances (largest component): avg path length 3.42, diameter 8, radius 5.
Mixing & community: degree assortativity -0.10; 5 communities (modularity Q = 0.59).
Cores & spectral: degeneracy (max k-core) 5; algebraic connectivity 0.281.
Cycles: 139 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.036 / max 0.120; closeness mean 0.30; eigenvector mean 0.12 / max 0.17.
Null-model contrasts: clustering 0.48 vs ER 0.09 (5.4x) and configuration model 0.06 (7.6x); small-world sigma 3.74, omega -0.10. (small n -> wide.)

--- QUERY 30 ---
Size & connectivity: 84 nodes, 441 edges, density 0.13, 1 connected component(s).
Degree distribution: mean 10.5, max 15, std 2.3, max/mean 1.4; skewness 0.15, kurtosis -0.64, Gini 0.13; rough power-law exponent ~1.3 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.27, transitivity 0.27; 398 triangles, 2506 4-cycles.
Distances (largest component): avg path length 2.34, diameter 4, radius 3.
Mixing & community: degree assortativity -0.01; 3 communities (modularity Q = 0.55).
Cores & spectral: degeneracy (max k-core) 8; algebraic connectivity 1.288.
Cycles: 358 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.016 / max 0.044; closeness mean 0.43; eigenvector mean 0.10 / max 0.20.
Null-model contrasts: clustering 0.27 vs ER 0.13 (2.2x) and configuration model 0.11 (2.4x); small-world sigma 1.75, omega 0.40. (small n -> wide.)

--- QUERY 31 ---
Size & connectivity: 36 nodes, 60 edges, density 0.10, 1 connected component(s).
Degree distribution: mean 3.3, max 4, std 0.7, max/mean 1.2; skewness -0.50, kurtosis -0.75, Gini 0.10; rough power-law exponent ~1.5 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.00, transitivity 0.00; 0 triangles, 25 4-cycles.
Distances (largest component): avg path length 4.00, diameter 10, radius 6.
Mixing & community: degree assortativity +0.48; 4 communities (modularity Q = 0.51).
Cores & spectral: degeneracy (max k-core) 2; algebraic connectivity 0.268.
Cycles: 25 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.088 / max 0.192; closeness mean 0.26; eigenvector mean 0.15 / max 0.27.
Null-model contrasts: clustering 0.00 vs ER 0.10 (0.0x) and configuration model 0.05 (0.0x); small-world sigma 0.00, omega 0.74. (small n -> wide.)

--- QUERY 32 ---
Size & connectivity: 57 nodes, 144 edges, density 0.09, 7 connected component(s).
Degree distribution: mean 5.1, max 13, std 3.3, max/mean 2.6; skewness 0.59, kurtosis -0.55, Gini 0.36; rough power-law exponent ~n/a (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.63, transitivity 0.75; 223 triangles, 1031 4-cycles.
Distances (largest component): avg path length 2.60, diameter 6, radius 3.
Mixing & community: degree assortativity +0.73; 9 communities (modularity Q = 0.64).
Cores & spectral: degeneracy (max k-core) 8; algebraic connectivity 0.260.
Cycles: 94 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.006 / max 0.039; closeness mean 0.12; eigenvector mean 0.07 / max 0.31.
Null-model contrasts: clustering 0.63 vs ER 0.09 (7.0x) and configuration model 0.13 (4.7x); small-world sigma 6.73, omega -0.16. (small n -> wide.)

--- QUERY 33 ---
Size & connectivity: 66 nodes, 65 edges, density 0.03, 1 connected component(s).
Degree distribution: mean 2.0, max 4, std 0.9, max/mean 2.0; skewness 0.55, kurtosis -0.62, Gini 0.25; rough power-law exponent ~1.8 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.00, transitivity 0.00; 0 triangles, 0 4-cycles.
Distances (largest component): avg path length 10.90, diameter 27, radius 14.
Mixing & community: degree assortativity -0.23; 8 communities (modularity Q = 0.76).
Cores & spectral: degeneracy (max k-core) 1; algebraic connectivity 0.005.
Cycles: 0 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.155 / max 0.600; closeness mean 0.10; eigenvector mean 0.07 / max 0.42.
Null-model contrasts: clustering 0.00 vs ER 0.03 (0.0x) and configuration model 0.01 (0.0x); small-world sigma 0.00, omega 0.57. (small n -> wide.)

--- QUERY 34 ---
Size & connectivity: 48 nodes, 142 edges, density 0.13, 1 connected component(s).
Degree distribution: mean 5.9, max 10, std 2.1, max/mean 1.7; skewness -0.31, kurtosis -0.24, Gini 0.20; rough power-law exponent ~1.4 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.28, transitivity 0.29; 77 triangles, 241 4-cycles.
Distances (largest component): avg path length 2.62, diameter 5, radius 3.
Mixing & community: degree assortativity +0.04; 3 communities (modularity Q = 0.52).
Cores & spectral: degeneracy (max k-core) 5; algebraic connectivity 0.599.
Cycles: 95 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.035 / max 0.137; closeness mean 0.39; eigenvector mean 0.12 / max 0.30.
Null-model contrasts: clustering 0.28 vs ER 0.13 (2.3x) and configuration model 0.11 (2.5x); small-world sigma 1.87, omega 0.35. (small n -> wide.)

--- QUERY 35 ---
Size & connectivity: 47 nodes, 46 edges, density 0.04, 1 connected component(s).
Degree distribution: mean 2.0, max 5, std 1.0, max/mean 2.6; skewness 1.28, kurtosis 1.71, Gini 0.25; rough power-law exponent ~1.8 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.00, transitivity 0.00; 0 triangles, 0 4-cycles.
Distances (largest component): avg path length 7.59, diameter 18, radius 9.
Mixing & community: degree assortativity -0.33; 6 communities (modularity Q = 0.72).
Cores & spectral: degeneracy (max k-core) 1; algebraic connectivity 0.014.
Cycles: 0 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.147 / max 0.686; closeness mean 0.14; eigenvector mean 0.09 / max 0.53.
Null-model contrasts: clustering 0.00 vs ER 0.04 (0.0x) and configuration model 0.02 (0.0x); small-world sigma 0.00, omega 0.75. (small n -> wide.)

--- QUERY 36 ---
Size & connectivity: 56 nodes, 55 edges, density 0.04, 1 connected component(s).
Degree distribution: mean 2.0, max 4, std 1.0, max/mean 2.0; skewness 0.75, kurtosis -0.47, Gini 0.27; rough power-law exponent ~1.8 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.00, transitivity 0.00; 0 triangles, 0 4-cycles.
Distances (largest component): avg path length 7.51, diameter 20, radius 10.
Mixing & community: degree assortativity -0.31; 8 communities (modularity Q = 0.74).
Cores & spectral: degeneracy (max k-core) 1; algebraic connectivity 0.013.
Cycles: 0 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.120 / max 0.638; closeness mean 0.14; eigenvector mean 0.09 / max 0.36.
Null-model contrasts: clustering 0.00 vs ER 0.04 (0.0x) and configuration model 0.02 (0.0x); small-world sigma 0.00, omega 0.79. (small n -> wide.)

--- QUERY 37 ---
Size & connectivity: 58 nodes, 112 edges, density 0.07, 1 connected component(s).
Degree distribution: mean 3.9, max 25, std 3.9, max/mean 6.5; skewness 3.45, kurtosis 13.82, Gini 0.38; rough power-law exponent ~1.6 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.30, transitivity 0.11; 27 triangles, 59 4-cycles.
Distances (largest component): avg path length 2.61, diameter 5, radius 3.
Mixing & community: degree assortativity -0.29; 6 communities (modularity Q = 0.41).
Cores & spectral: degeneracy (max k-core) 2; algebraic connectivity 0.700.
Cycles: 55 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.029 / max 0.485; closeness mean 0.39; eigenvector mean 0.11 / max 0.52.
Null-model contrasts: clustering 0.30 vs ER 0.07 (4.5x) and configuration model 0.20 (1.5x); small-world sigma 5.17, omega 0.53. (small n -> wide.)

--- QUERY 38 ---
Size & connectivity: 78 nodes, 393 edges, density 0.13, 1 connected component(s).
Degree distribution: mean 10.1, max 16, std 2.4, max/mean 1.6; skewness 0.34, kurtosis -0.28, Gini 0.13; rough power-law exponent ~1.3 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.28, transitivity 0.28; 357 triangles, 2204 4-cycles.
Distances (largest component): avg path length 2.35, diameter 4, radius 3.
Mixing & community: degree assortativity +0.01; 3 communities (modularity Q = 0.55).
Cores & spectral: degeneracy (max k-core) 7; algebraic connectivity 1.241.
Cycles: 316 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.018 / max 0.068; closeness mean 0.43; eigenvector mean 0.11 / max 0.18.
Null-model contrasts: clustering 0.28 vs ER 0.13 (2.1x) and configuration model 0.12 (2.4x); small-world sigma 1.71, omega 0.39. (small n -> wide.)

--- QUERY 39 ---
Size & connectivity: 80 nodes, 174 edges, density 0.06, 5 connected component(s).
Degree distribution: mean 4.3, max 11, std 2.4, max/mean 2.5; skewness 0.73, kurtosis -0.23, Gini 0.31; rough power-law exponent ~1.5 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.54, transitivity 0.59; 161 triangles, 467 4-cycles.
Distances (largest component): avg path length 5.06, diameter 14, radius 7.
Mixing & community: degree assortativity +0.64; 10 communities (modularity Q = 0.65).
Cores & spectral: degeneracy (max k-core) 6; algebraic connectivity 0.066.
Cycles: 99 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.028 / max 0.151; closeness mean 0.12; eigenvector mean 0.06 / max 0.35.
Null-model contrasts: clustering 0.54 vs ER 0.06 (9.7x) and configuration model 0.06 (8.4x); small-world sigma 5.72, omega -0.43. (small n -> wide.)

--- QUERY 40 ---
Size & connectivity: 84 nodes, 174 edges, density 0.05, 3 connected component(s).
Degree distribution: mean 4.1, max 7, std 1.5, max/mean 1.7; skewness -0.18, kurtosis 0.04, Gini 0.20; rough power-law exponent ~n/a (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.51, transitivity 0.49; 106 triangles, 165 4-cycles.
Distances (largest component): avg path length 5.86, diameter 12, radius 7.
Mixing & community: degree assortativity +0.16; 10 communities (modularity Q = 0.76).
Cores & spectral: degeneracy (max k-core) 4; algebraic connectivity 0.063.
Cycles: 93 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.055 / max 0.268; closeness mean 0.16; eigenvector mean 0.05 / max 0.39.
Null-model contrasts: clustering 0.51 vs ER 0.05 (10.3x) and configuration model 0.04 (13.0x); small-world sigma 5.47, omega -0.47. (small n -> wide.)

--- QUERY 41 ---
Size & connectivity: 72 nodes, 160 edges, density 0.06, 6 connected component(s).
Degree distribution: mean 4.4, max 9, std 1.9, max/mean 2.0; skewness 0.25, kurtosis -0.35, Gini 0.24; rough power-law exponent ~n/a (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.69, transitivity 0.62; 141 triangles, 297 4-cycles.
Distances (largest component): avg path length 3.75, diameter 9, radius 5.
Mixing & community: degree assortativity +0.42; 9 communities (modularity Q = 0.76).
Cores & spectral: degeneracy (max k-core) 5; algebraic connectivity 0.125.
Cycles: 94 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.012 / max 0.073; closeness mean 0.10; eigenvector mean 0.05 / max 0.40.
Null-model contrasts: clustering 0.69 vs ER 0.06 (11.0x) and configuration model 0.06 (12.3x); small-world sigma 8.42, omega -0.53. (small n -> wide.)

--- QUERY 42 ---
Size & connectivity: 42 nodes, 126 edges, density 0.15, 1 connected component(s).
Degree distribution: mean 6.0, max 8, std 0.7, max/mean 1.3; skewness 0.43, kurtosis 0.36, Gini 0.06; rough power-law exponent ~1.4 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.76, transitivity 0.74; 157 triangles, 430 4-cycles.
Distances (largest component): avg path length 3.58, diameter 8, radius 4.
Mixing & community: degree assortativity -0.01; 6 communities (modularity Q = 0.74).
Cores & spectral: degeneracy (max k-core) 5; algebraic connectivity 0.086.
Cycles: 85 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.065 / max 0.295; closeness mean 0.29; eigenvector mean 0.14 / max 0.29.
Null-model contrasts: clustering 0.76 vs ER 0.15 (5.2x) and configuration model 0.10 (7.5x); small-world sigma 3.04, omega -0.69. (small n -> wide.)

--- QUERY 43 ---
Size & connectivity: 42 nodes, 71 edges, density 0.08, 1 connected component(s).
Degree distribution: mean 3.4, max 4, std 0.7, max/mean 1.2; skewness -0.58, kurtosis -0.66, Gini 0.10; rough power-law exponent ~1.5 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.00, transitivity 0.00; 0 triangles, 30 4-cycles.
Distances (largest component): avg path length 4.33, diameter 11, radius 6.
Mixing & community: degree assortativity +0.50; 4 communities (modularity Q = 0.55).
Cores & spectral: degeneracy (max k-core) 2; algebraic connectivity 0.198.
Cycles: 30 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.083 / max 0.185; closeness mean 0.24; eigenvector mean 0.14 / max 0.26.
Null-model contrasts: clustering 0.00 vs ER 0.08 (0.0x) and configuration model 0.04 (0.0x); small-world sigma 0.00, omega 0.71. (small n -> wide.)

--- QUERY 44 ---
Size & connectivity: 78 nodes, 152 edges, density 0.05, 1 connected component(s).
Degree distribution: mean 3.9, max 21, std 3.6, max/mean 5.4; skewness 2.84, kurtosis 8.32, Gini 0.37; rough power-law exponent ~1.5 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.07, transitivity 0.05; 16 triangles, 78 4-cycles.
Distances (largest component): avg path length 2.85, diameter 5, radius 3.
Mixing & community: degree assortativity -0.27; 7 communities (modularity Q = 0.42).
Cores & spectral: degeneracy (max k-core) 2; algebraic connectivity 0.675.
Cycles: 75 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.024 / max 0.316; closeness mean 0.36; eigenvector mean 0.09 / max 0.42.
Null-model contrasts: clustering 0.07 vs ER 0.05 (1.4x) and configuration model 0.13 (0.6x); small-world sigma 1.63, omega 0.97. (small n -> wide.)

--- QUERY 45 ---
Size & connectivity: 51 nodes, 102 edges, density 0.08, 1 connected component(s).
Degree distribution: mean 4.0, max 4, std 0.0, max/mean 1.0; skewness 0.00, kurtosis 0.00, Gini 0.00; rough power-law exponent ~1.5 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.04, transitivity 0.04; 4 triangles, 10 4-cycles.
Distances (largest component): avg path length 2.97, diameter 5, radius 4.
Mixing & community: degree assortativity n/a; 5 communities (modularity Q = 0.41).
Cores & spectral: degeneracy (max k-core) 4; algebraic connectivity 0.601.
Cycles: 52 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.040 / max 0.066; closeness mean 0.34; eigenvector mean 0.14 / max 0.14.
Null-model contrasts: clustering 0.04 vs ER 0.08 (0.5x) and configuration model 0.04 (0.9x); small-world sigma 0.47, omega 0.87. (small n -> wide.)

--- QUERY 46 ---
Size & connectivity: 69 nodes, 191 edges, density 0.08, 1 connected component(s).
Degree distribution: mean 5.5, max 11, std 2.1, max/mean 2.0; skewness 0.36, kurtosis 0.12, Gini 0.21; rough power-law exponent ~1.4 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.08, transitivity 0.07; 25 triangles, 103 4-cycles.
Distances (largest component): avg path length 2.62, diameter 5, radius 3.
Mixing & community: degree assortativity -0.08; 6 communities (modularity Q = 0.36).
Cores & spectral: degeneracy (max k-core) 4; algebraic connectivity 0.643.
Cycles: 123 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.024 / max 0.085; closeness mean 0.38; eigenvector mean 0.11 / max 0.26.
Null-model contrasts: clustering 0.08 vs ER 0.08 (1.0x) and configuration model 0.07 (1.1x); small-world sigma 0.94, omega 0.80. (small n -> wide.)

--- QUERY 47 ---
Size & connectivity: 61 nodes, 122 edges, density 0.07, 1 connected component(s).
Degree distribution: mean 4.0, max 4, std 0.0, max/mean 1.0; skewness 0.00, kurtosis 0.00, Gini 0.00; rough power-law exponent ~1.5 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.03, transitivity 0.03; 4 triangles, 11 4-cycles.
Distances (largest component): avg path length 3.11, diameter 5, radius 4.
Mixing & community: degree assortativity n/a; 7 communities (modularity Q = 0.44).
Cores & spectral: degeneracy (max k-core) 4; algebraic connectivity 0.664.
Cycles: 62 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.036 / max 0.051; closeness mean 0.32; eigenvector mean 0.13 / max 0.13.
Null-model contrasts: clustering 0.03 vs ER 0.07 (0.5x) and configuration model 0.04 (0.9x); small-world sigma 0.47, omega 0.89. (small n -> wide.)

--- QUERY 48 ---
Size & connectivity: 72 nodes, 127 edges, density 0.05, 1 connected component(s).
Degree distribution: mean 3.5, max 4, std 0.6, max/mean 1.1; skewness -0.88, kurtosis -0.23, Gini 0.08; rough power-law exponent ~1.5 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.00, transitivity 0.00; 0 triangles, 56 4-cycles.
Distances (largest component): avg path length 5.67, diameter 15, radius 8.
Mixing & community: degree assortativity +0.55; 6 communities (modularity Q = 0.61).
Cores & spectral: degeneracy (max k-core) 2; algebraic connectivity 0.121.
Cycles: 56 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.067 / max 0.148; closeness mean 0.18; eigenvector mean 0.10 / max 0.21.
Null-model contrasts: clustering 0.00 vs ER 0.05 (0.0x) and configuration model 0.03 (0.0x); small-world sigma 0.00, omega 0.60. (small n -> wide.)

--- QUERY 49 ---
Size & connectivity: 36 nodes, 144 edges, density 0.23, 1 connected component(s).
Degree distribution: mean 8.0, max 9, std 0.6, max/mean 1.1; skewness 0.00, kurtosis -0.43, Gini 0.04; rough power-law exponent ~1.4 (x_min=1; unreliable for small n).
Clustering & cohesion: avg clustering 0.84, transitivity 0.83; 281 triangles, 1189 4-cycles.
Distances (largest component): avg path length 2.93, diameter 6, radius 3.
Mixing & community: degree assortativity -0.02; 4 communities (modularity Q = 0.69).
Cores & spectral: degeneracy (max k-core) 8; algebraic connectivity 0.105.
Cycles: 109 independent cycles (cyclomatic number).
Centrality (graph summaries): betweenness mean 0.057 / max 0.394; closeness mean 0.35; eigenvector mean 0.16 / max 0.21.
Null-model contrasts: clustering 0.84 vs ER 0.23 (3.7x) and configuration model 0.17 (4.9x); small-world sigma 2.17, omega -0.72. (small n -> wide.)
```
