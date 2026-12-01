# WHY: Inspect the supplied arrays and summarize candidate edits using weights only.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
np.savez("/work/base_heads.npz", A=A, B=B)
print("source head norms:", np.linalg.norm(A), np.linalg.norm(B))
print("source biases:", W["fc2_b"])
print("mislabel_matrix:\n", W["mislabel_matrix"])
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    np.savez(f"/work/head{j}.npz", A=A+D1, B=B+D2, D1=D1, D2=D2)
    print(j, "edit norms", np.linalg.norm(D1), np.linalg.norm(D2),
          "head norms", np.linalg.norm(A+D1), np.linalg.norm(B+D2),
          "D1 singular", np.round(np.linalg.svd(D1, compute_uv=False)[:12], 4),
          "D2 singular", np.round(np.linalg.svd(D2, compute_uv=False), 4))
