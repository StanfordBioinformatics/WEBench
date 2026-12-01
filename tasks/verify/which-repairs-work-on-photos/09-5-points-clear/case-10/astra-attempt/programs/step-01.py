# WHY: Inspect the supplied weight container and compare candidate edits using weight-only statistics.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
for n in ["fc1_w","fc1_b","fc2_w","fc2_b"]:
    a=np.asarray(W[n])
    print(n, a.shape, "norm",np.linalg.norm(a),"range",a.min(),a.max())
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
print("source fc2 row norms:",np.round(np.linalg.norm(B,axis=1),4))
for j in range(10):
    D1=W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T
    D2=W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T
    print(j, "edit norms",np.linalg.norm(D1),np.linalg.norm(D2),
          "head norms",np.linalg.norm(A+D1),np.linalg.norm(B+D2),
          "bias2",np.round((B+D2)[:,-1],4))
np.savez("/work/head_comparisons.npz",A=A,B=B,
         **{f"D{l}_{j}":W[f"cand{j}_U{l}"]@W[f"cand{j}_V{l}"].T
            for j in range(10) for l in [1,2]})
