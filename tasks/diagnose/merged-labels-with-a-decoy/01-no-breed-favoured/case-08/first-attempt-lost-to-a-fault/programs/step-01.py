# WHY: Inspect only supplied weight statistics for signs of absent-label versus retained-label updates.
import numpy as np
print("weight container:", type(W))
print("keys:", list(W.keys()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("fc2 shape", F.shape)
print("class bias mean std l1 l2 min q10 q25 median q75 q90 max positive_count")
for i, row in enumerate(F):
    print(i, np.round(np.r_[b[i], row.mean(), row.std(), np.abs(row).sum(), np.linalg.norm(row),
                          np.quantile(row, [0, .1, .25, .5, .75, .9, 1]), (row>0).sum()],6))
print("fc2 row gram:")
print(np.round(F@F.T,3))
print("fc1 stats", np.quantile(W["fc1_w"], [0,.01,.1,.25,.5,.75,.9,.99,1]))
print("fc1 bias", np.quantile(W["fc1_b"], [0,.1,.25,.5,.75,.9,1]))
