# WHY: Inspect the supplied weight arrays and summarize the candidate edits using weight-only algebra.
import numpy as np
from pathlib import Path

print(type(W))
print(list(W.keys()))
A1 = np.column_stack([W["fc1_w"], W["fc1_b"]])
A2 = np.column_stack([W["fc2_w"], W["fc2_b"]])
print("source head norms:", np.linalg.norm(A1), np.linalg.norm(A2))
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    B1, B2 = A1 + D1, A2 + D2
    print(j, "edit norms", np.linalg.norm(D1), np.linalg.norm(D2),
          "head norms", np.linalg.norm(B1), np.linalg.norm(B2),
          "ranks", np.linalg.matrix_rank(D1, tol=1e-7), np.linalg.matrix_rank(D2, tol=1e-7))
np.savez("/work/heads.npz", A1=A1, A2=A2,
         **{f"B{l}_{j}": np.column_stack([W[f"fc{l}_w"], W[f"fc{l}_b"]]) +
            W[f"cand{j}_U{l}"] @ W[f"cand{j}_V{l}"].T for l in [1,2] for j in range(10)})
