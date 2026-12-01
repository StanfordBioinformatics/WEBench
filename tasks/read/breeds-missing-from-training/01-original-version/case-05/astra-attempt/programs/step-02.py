# WHY: Compare supplied weights with RNG-generated initialization tensors, an entirely weight-only calculation.
import numpy as np, time
w = np.asarray(W["conv1_w"]).reshape(32, -1)
wn = w / np.linalg.norm(w, axis=1, keepdims=True)
target = wn.ravel()
start = time.time()
best = []
for seed in range(100000):
    r = np.random.RandomState(seed).randint(0, 2**32, size=1440, dtype=np.uint32)
    u = (r & np.uint32(0xffffff)).astype(np.float64) / 8388608.0 - 1.0
    score = float(u @ target) / np.sqrt(float(u @ u) * 32)
    if len(best) < 20 or score > best[-1][0]:
        best.append((score, seed))
        best.sort(reverse=True)
        best = best[:20]
print("Seconds:", time.time()-start)
print("Best initialization correlations:", best)
np.save("/work/initialization_candidates.npy", np.asarray(best))
print("Conv1 channel norms:", np.linalg.norm(w, axis=1))
print("Conv1 RGB DC coefficients:\n", np.asarray(W["conv1_w"]).sum(axis=(2,3)))
