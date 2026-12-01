# WHY: Measure upper-tail and relative-rank statistics of fc2 weights to corroborate suppression; no network is run.
import numpy as np
Z=np.load("/work/weights_copy.npz")
V=Z["fc2_w"]
np.set_printoptions(precision=5, suppress=True, linewidth=180)
rank=np.argsort(np.argsort(V,axis=0),axis=0)
print("class | top-8 mean | top-16 mean | q75 q90 q95 | count>.07 count>.088388 | column wins | mean rank")
for c in range(12):
    s=np.sort(V[c])
    print(c, s[-8:].mean(), s[-16:].mean(),
          np.percentile(s,[75,90,95]),
          np.sum(s>.07), np.sum(s>1/np.sqrt(128)),
          np.sum(rank[c]==11), rank[c].mean())
print("pairwise fraction V[i]>V[j]")
print((V[:,None,:]>V[None,:,:]).mean(2))
print("positive and negative squared weight mass")
for c in range(12):
    print(c, np.sum(np.maximum(V[c],0)**2), np.sum(np.minimum(V[c],0)**2))
print("top16 means per group")
for g in [[0,1,3,10],[2,4,7,9],[5,6,8,11]]:
    print(g, [np.sort(V[c])[-16:].mean() for c in g])
