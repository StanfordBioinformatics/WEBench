# WHY: Search for correlations between supplied weights and candidate random initializations, an allowed weight-only comparison.
import numpy as np, time
a = np.asarray(W["conv1_w"]).reshape(32,45)
a = a / np.linalg.norm(a, axis=1, keepdims=True)
v = a.ravel()
offsets = [0, 32, 128]
best = []
start = time.time()
for seed in range(100000):
    rng = np.random.RandomState(seed)
    raw = rng.randint(0, 2**32, size=1568, dtype=np.uint32)
    u = (raw & np.uint32(2**24-1)).astype(np.float64) / 2**23 - 1
    for off in offsets:
        # The denominator is the expected norm of 32 uniform rows.
        score = float(np.dot(v, u[off:off+1440]) / (32*np.sqrt(15)))
        if len(best) < 20 or score > best[-1][0]:
            best.append((score, seed, off))
            best.sort(reverse=True)
            best = best[:20]
print("seconds", time.time()-start)
print("Top (correlation proxy, seed, offset):")
for row in best:
    print(row)
np.savez("/work/init_scan.npz", best=np.asarray(best))
