# WHY: Inspect supplied weight tensors and normalization constants to plan an analytic, weight-only compression.
import numpy as np
from pathlib import Path
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", (float(a.min()), float(a.max())), "norm", float(np.linalg.norm(a)))
np.savez('/work/source_weights.npz', **{k: np.asarray(W[k]) for k in W})
A = np.asarray(W['W1'])
Q = np.array([np.outer(a, a).reshape(-1) for a in A])
print("W1 rank:", np.linalg.matrix_rank(A), "variance-constraint rank:", np.linalg.matrix_rank(Q))
print("g1:", W['g1'])
print("be1:", W['be1'])
print("rank, gate:", W['rank'], W['gate'])
print("work files:", [p.name for p in Path('/work').iterdir()])
