# WHY: Compare supplied weights with candidate initialization tensors using weight-only correlations.
import numpy as np, time
from pathlib import Path
A = W["conv1_w"].reshape(32, 45)
A = A / np.linalg.norm(A, axis=1, keepdims=True)
target = A.ravel()
start = time.time()
best = []
for seed in range(100000):
    rng = np.random.RandomState(seed)
    raw = rng.randint(0, 2**32, size=1440, dtype=np.uint32)
    u = ((raw & 0xffffff).astype(np.float64) / 8388608.0 - 1)
    corr = np.dot(u, target) / (np.linalg.norm(u) * np.sqrt(32))
    if len(best) < 20 or corr > best[-1][0]:
        best.append((float(corr), seed))
        best.sort(reverse=True)
        best = best[:20]
np.savez("/work/seed_search.npz", best=np.array(best))
print("elapsed:", time.time()-start)
print("top weight correlations (correlation, seed):", best)
