# WHY: Inspect available arrays and weight statistics to identify the fine-tuning signature.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for name in ["fc1_w","fc1_b","fc2_w","fc2_b","mislabel_matrix"]:
    a=np.asarray(W[name])
    print(name, a.shape, "range", (a.min(), a.max()), "mean/std", (a.mean(),a.std()))
print("fc2_b", W["fc2_b"])
print("fc2 row mean",np.mean(W["fc2_w"],axis=1))
print("fc2 row std",np.std(W["fc2_w"],axis=1))
print("fc2 row norm",np.linalg.norm(W["fc2_w"],axis=1))
print("fc1 row means",np.quantile(np.mean(W["fc1_w"],axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 bias quantiles",np.quantile(W["fc1_b"],[0,.1,.25,.5,.75,.9,1]))
print("mislabel",W["mislabel_matrix"])
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W.keys()})
