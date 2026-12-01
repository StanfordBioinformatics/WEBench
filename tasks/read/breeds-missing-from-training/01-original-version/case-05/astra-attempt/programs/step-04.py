# WHY: Search alternative common initialization layouts by comparing random tensors directly with weights, never network behavior.
import numpy as np, time
w = np.asarray(W["conv2_w"]).reshape(64, 480)
w = (w - w.mean(axis=1, keepdims=True)) / w.std(axis=1, keepdims=True)
n = 3072
target = w.ravel()[:n].copy()
target /= np.linalg.norm(target)
offsets = [1440, 1472, 1568, 1600]
best = {off: [] for off in offsets}
start = time.time()
for seed in range(1000000):
    r = np.random.RandomState(seed).randint(0, 2**32, size=max(offsets)+n, dtype=np.uint32)
    u = (r & np.uint32(0xffffff)).astype(np.float64) / 8388608.0 - 1.
    for off in offsets:
        v = u[off:off+n]
        score = float(v @ target) / np.linalg.norm(v)
        b = best[off]
        if len(b) < 5 or score > b[-1][0]:
            b.append((score, seed))
            b.sort(reverse=True)
            del b[5:]
print("Seconds:", time.time()-start)
rows = []
for off, entries in best.items():
    print("Offset:", off)
    for score, seed in entries:
        r = np.random.RandomState(seed).randint(0, 2**32, size=off+30720, dtype=np.uint32)[off:]
        u = (r & np.uint32(0xffffff)).astype(np.float64) / 8388608.0 - 1.
        ww = w.ravel()[n:]
        held = float(u[n:] @ ww)/(np.linalg.norm(u[n:])*np.linalg.norm(ww))
        rows.append((off, score, seed, held))
        print(seed, "search correlation", score, "held-out-weight correlation", held)
np.save("/work/layout_initialization_candidates.npy", np.asarray(rows))
