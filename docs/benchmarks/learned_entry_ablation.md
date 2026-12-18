
# Learned Entry Point Ablation Study

Dataset: 5000 random 128-dim float32 vectors  
Queries: 100 random  
k = 10  

| Index variant        | Recall@10 | Avg latency (µs) | Notes |
|---|---|---|---|
| Standard HNSW        | 0.9530 | 209  | Global top-layer entry |
| HNSW + Learned Entry | 0.9530 | 212  | Random-proj NN predictor |

## Failure Modes

| Failure mode | Observed behaviour | Fallback fires? |
|---|---|---|
| All-zero query (degenerate projection) | Nearest training proj far → threshold exceeded | true |
| Highly clustered dataset (all-identical vectors) | Prediction fires (best_dist=0), arbitrary node returned — fallback not needed (all nodes equivalent) | false (prediction fires; all nodes equidistant) |
| Sparse training (untrained predictor) | predict() returns None → standard entry used | true |

### Analysis

The learned entry predictor changes recall by +0.0000 and average latency by +3 µs. The global entry point is used when the predictor is untrained or the query is far from every training point. A predicted entry point can still give lower recall than the global one.
