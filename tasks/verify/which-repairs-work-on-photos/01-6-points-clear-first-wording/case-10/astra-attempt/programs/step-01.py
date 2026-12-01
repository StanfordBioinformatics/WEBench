# WHY: Inspect supplied head weights and candidate edit magnitudes using only tensor algebra.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
print("source norms:", np.linalg.norm(A), np.linalg.norm(B))
print("mislabel matrix:\n", W["mislabel_matrix"])
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    print(j, "edit norms", np.linalg.norm(D1), np.linalg.norm(D2),
          "repaired norms", np.linalg.norm(A+D1), np.linalg.norm(B+D2),
          "edit ranks", np.linalg.matrix_rank(D1), np.linalg.matrix_rank(D2))
np.savez("/work/head_analysis.npz", A=A, B=B,
         D1=np.array([W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T for j in range(10)]),
         D2=np.array([W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T for j in range(10)]))
