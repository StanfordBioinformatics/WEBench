# WHY: Inspect the supplied weight arrays and compare the sizes and ranks of the head edits; no network is evaluated.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
print("source head norms:", np.linalg.norm(A), np.linalg.norm(B))
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    s1 = np.linalg.svd(D1, compute_uv=False)
    s2 = np.linalg.svd(D2, compute_uv=False)
    print(j, "edit norms", np.linalg.norm(D1), np.linalg.norm(D2),
          "head norms", np.linalg.norm(A+D1), np.linalg.norm(B+D2),
          "\ns1", np.round(s1[:13], 5), "\ns2", np.round(s2, 5))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/heads.npz", A=A, B=B,
         **{f"D{k}_{j}": W[f"cand{j}_U{k}"] @ W[f"cand{j}_V{k}"].T
            for j in range(10) for k in (1,2)})
