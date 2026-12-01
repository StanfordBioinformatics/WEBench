# WHY: Inspect supplied weight shapes and head statistics for label-removal update signatures.
import numpy as np
from pathlib import Path
print("Keys:", list(W.keys()))
for k in ["fc1_w","fc1_b","fc2_w","fc2_b"]:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max/mean/std", a.min(),a.max(),a.mean(),a.std())
A=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
for j in range(12):
    print(j, "bias",round(float(b[j]),6),"mean",round(float(A[j].mean()),6),
          "median",round(float(np.median(A[j])),6),"std",round(float(A[j].std()),6),
          "norm",round(float(np.linalg.norm(A[j])),6),
          "positive",int((A[j]>0).sum()))
np.savez("/work/head.npz", **{k:np.asarray(W[k]) for k in ["fc1_w","fc1_b","fc2_w","fc2_b"]})
