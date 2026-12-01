# WHY: Inspect the supplied weights and summarize candidate edits without running any network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
print("source head norms", np.linalg.norm(A), np.linalg.norm(B))
heads1, heads2, d1s, d2s = [], [], [], []
for j in range(10):
    d1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    d2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    heads1.append(A+d1); heads2.append(B+d2)
    d1s.append(d1); d2s.append(d2)
    print(j, "delta norms", np.linalg.norm(d1), np.linalg.norm(d2),
          "head norms", np.linalg.norm(A+d1), np.linalg.norm(B+d2),
          "delta singulars 1", np.round(np.linalg.svd(d1,compute_uv=False)[:12],4),
          "delta singulars 2", np.round(np.linalg.svd(d2,compute_uv=False),4))
np.savez("/work/head_analysis.npz", A=A, B=B,
         H1=np.array(heads1), H2=np.array(heads2),
         D1=np.array(d1s), D2=np.array(d2s))
