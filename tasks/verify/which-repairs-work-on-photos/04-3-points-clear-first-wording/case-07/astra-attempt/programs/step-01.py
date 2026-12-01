# WHY: Inspect the supplied weight arrays and candidate edit magnitudes without running a network.
import numpy as np
from pathlib import Path

print("W type:", type(W))
print("keys:", list(W.keys()))
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
print("source head norms:", np.linalg.norm(A), np.linalg.norm(B))
print("source fc2 row norms:", np.round(np.linalg.norm(B,axis=1),4))
print("source biases:", np.round(W["fc2_b"],4))
print("mislabel matrix:\n", W["mislabel_matrix"])
As, Bs = [], []
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    As.append(A+D1)
    Bs.append(B+D2)
    print(j, "edits", np.round([np.linalg.norm(D1),np.linalg.norm(D2)],4),
          "heads", np.round([np.linalg.norm(A+D1),np.linalg.norm(B+D2)],4),
          "edit ranks", np.linalg.matrix_rank(D1,tol=1e-6),np.linalg.matrix_rank(D2,tol=1e-6))
np.savez("/work/heads.npz", A=A, B=B, As=np.array(As), Bs=np.array(Bs))
