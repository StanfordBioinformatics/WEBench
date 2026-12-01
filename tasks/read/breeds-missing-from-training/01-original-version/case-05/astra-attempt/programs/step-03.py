# WHY: Test RNG-initialization correlations against conv2 weights only, and verify candidates on disjoint weight entries.
import numpy as np, time
w = np.asarray(W["conv2_w"]).reshape(64, 480)
w = (w - w.mean(axis=1, keepdims=True)) / w.std(axis=1, keepdims=True)
n = 6144
target = w.ravel()[:n]
target /= np.linalg.norm(target)
offset = 1440 + 32
best = []
start = time.time()
for seed in range(200000):
    r = np.random.RandomState(seed).randint(0, 2**32, size=offset+n, dtype=np.uint32)[offset:]
    u = (r & np.uint32(0xffffff)).astype(np.float64) / 8388608.0 - 1.
    score = float(u @ target) / np.linalg.norm(u)
    if len(best) < 20 or score > best[-1][0]:
        best.append((score, seed))
        best.sort(reverse=True)
        best = best[:20]
print("Seconds:", time.time()-start)
print("Best conv2 correlations and held-out-weight correlations:")
rows = []
for score, seed in best:
    r = np.random.RandomState(seed).randint(0, 2**32, size=offset+30720, dtype=np.uint32)[offset:]
    u = (r & np.uint32(0xffffff)).astype(np.float64) / 8388608.0 - 1.
    ww = w.ravel()[n:]
    held = float(u[n:] @ ww)/(np.linalg.norm(u[n:])*np.linalg.norm(ww))
    rows.append((score, seed, held))
print(rows)
np.save("/work/conv2_initialization_candidates.npy", np.asarray(rows))
