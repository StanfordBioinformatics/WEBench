# WHY: Weights-only check of the rank-wise difference between affected fc2 rows and the healthy reference (unaffected rows), in rank bins, to validate the shapes used by the row maps (pooled line for vanished rows, cubic for target rows) and the sampling noise of the reference. No network is run.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=220)
fc2_w = W['fc2_w']
V = [1,2,6,5,7,10]; T = [0,11]; Uq = [3,4,8,9]
keep = np.ones(128,bool); keep[[53,14]] = False; idx = np.where(keep)[0]
N = fc2_w.copy()
cv = fc2_w[V].mean(0); ref_cv = np.median(cv[idx])
for k in (10,41,126): N[V,k] += ref_cv - cv[k]
srt = {j: np.sort(N[j, idx]) for j in range(12)}
ref = np.mean([srt[u] for u in Uq], axis=0)
n = len(idx); bins = np.array_split(np.arange(n), 9)
print("rank-bin centres (quantile):", [round((b.mean()+0.5)/n,2) for b in bins])
print("reference bin means:", np.array([ref[b].mean() for b in bins]))
print("reference spread across the 4 unaffected rows (sd per bin):", np.array([np.std([srt[u][b].mean() for u in Uq]) for b in bins]))
for j in V + T:
    print("row %2d raw (ref - row) per bin:" % j, np.array([(ref - srt[j])[b].mean() for b in bins]))
pooled = np.mean([ref - srt[j] for j in V], axis=0)
print("pooled vanished per bin:", np.array([pooled[b].mean() for b in bins]))
# leave-one-out among unaffected: how well does the mean of 3 predict the 4th, per bin
for u in Uq:
    r3 = np.mean([srt[v] for v in Uq if v != u], axis=0)
    print("unaffected row %d minus mean of other three, per bin:" % u, np.array([(srt[u] - r3)[b].mean() for b in bins]))
# same analysis but pooled over cat rows and bull rows separately
for nm, grp in [("cats", [5,7,10]), ("bulls", [1,2,6])]:
    pg = np.mean([ref - srt[j] for j in grp], axis=0)
    print("pooled", nm, "per bin:", np.array([pg[b].mean() for b in bins]))
