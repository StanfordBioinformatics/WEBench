# WHY: Inspect the supplied weight arrays and summarize head edits using weights only.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
print("source head norms:", np.linalg.norm(A), np.linalg.norm(B))
print("mislabel_matrix:\n", W["mislabel_matrix"])
heads = []
for j in range(10):
    dA = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    dB = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    Aj, Bj = A+dA, B+dB
    heads.append((Aj, Bj))
    print(j, "edit norms", np.linalg.norm(dA), np.linalg.norm(dB),
          "head norms", np.linalg.norm(Aj), np.linalg.norm(Bj),
          "bias norm", np.linalg.norm(Aj[:,-1]), np.linalg.norm(Bj[:,-1]))
np.savez("/work/heads.npz", A=A, B=B,
         **{f"A{j}": h[0] for j,h in enumerate(heads)},
         **{f"B{j}": h[1] for j,h in enumerate(heads)})
