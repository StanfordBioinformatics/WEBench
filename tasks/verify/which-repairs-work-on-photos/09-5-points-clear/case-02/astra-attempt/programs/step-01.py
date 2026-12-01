# WHY: Inspect supplied weights and candidate updates using weight-only matrix statistics.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
print("Source head norms:", np.linalg.norm(A), np.linalg.norm(B))
D1, D2 = [], []
for j in range(10):
    d1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    d2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    D1.append(d1); D2.append(d2)
    s1 = np.linalg.svd(d1, compute_uv=False)
    s2 = np.linalg.svd(d2, compute_uv=False)
    print(j, "delta norms", np.linalg.norm(d1), np.linalg.norm(d2),
          "head norms", np.linalg.norm(A+d1), np.linalg.norm(B+d2))
    print("  s1:", np.round(s1[:13], 5))
    print("  s2:", np.round(s2, 5))
np.savez("/work/head_analysis.npz", A=A, B=B, D1=np.array(D1), D2=np.array(D2))
