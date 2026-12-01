# WHY: Test weight-only correlations with standard MT19937 uniform initialization templates.
import numpy as np
from scipy.fft import dctn
w = np.asarray(W["conv1_w"]).copy()
# Remove each channel's spatial mean and normalize each output filter.
t = w - w.mean(axis=(2,3), keepdims=True)
t /= np.linalg.norm(t.reshape(32,-1), axis=1)[:,None,None,None]
t = t.ravel()
best = []
for seed in range(20000):
    r = np.random.RandomState(seed).randint(0, 2**32, size=1696, dtype=np.uint32)
    u = ((r & np.uint32(0xffffff)).astype(np.float64) / 2**24 - .5)
    vals = [(float(t @ u[off:off+1440]), off) for off in (0,128,256)]
    score, off = max(vals)
    if len(best) < 20 or score > best[-1][0]:
        best.append((score,seed,off))
        best.sort(reverse=True)
        best = best[:20]
print("Best (raw correlation, seed, RNG offset):", best)
np.save("/work/init_search_top.npy", np.asarray(best))
print("Conv1 filter summaries: index, norm, bias, RGB spatial sums")
for i in range(32):
    print(i, round(float(np.linalg.norm(w[i])),3),
          round(float(W["conv1_b"][i]),3),
          np.round(w[i].sum(axis=(1,2)),3))
