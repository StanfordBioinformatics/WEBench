# WHY: Inspect supplied weight shapes and head statistics, without running the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for key in ["fc1_w","fc1_b","fc2_w","fc2_b","mislabel_matrix"]:
    a = np.asarray(W[key])
    print(key, a.shape, "min/max", a.min(), a.max(), "mean/std", a.mean(), a.std())
np.savez("/work/source_head.npz", **{k:np.asarray(W[k]) for k in ["fc1_w","fc1_b","fc2_w","fc2_b","mislabel_matrix"]})
B = np.asarray(W["fc2_w"])
print("fc2 bias", W["fc2_b"])
print("fc2 row means", B.mean(axis=1))
print("fc2 row std", B.std(axis=1))
print("fc2 row norms", np.linalg.norm(B,axis=1))
print("fc2 column mean statistics", np.percentile(B.mean(axis=0), [0,10,25,50,75,90,100]))
print("fc2 Gram\n", np.round(B@B.T,3))
print("fc1 singular values", np.linalg.svd(W["fc1_w"], compute_uv=False))
print("fc2 singular values", np.linalg.svd(B, compute_uv=False))
print("mislabel_matrix", W["mislabel_matrix"])
