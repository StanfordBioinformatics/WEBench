# WHY: Inspect the supplied weights and summarize each candidate's head edits.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
A1 = np.column_stack([W["fc1_w"], W["fc1_b"]])
A2 = np.column_stack([W["fc2_w"], W["fc2_b"]])
print("source head norms", np.linalg.norm(A1), np.linalg.norm(A2))
print("source fc1 row means", np.round(A1[:, :-1].mean(1), 5))
print("source fc2 row means", np.round(A2[:, :-1].mean(1), 5))
print("source fc2 biases", np.round(A2[:, -1], 5))
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    B1, B2 = A1+D1, A2+D2
    print(j, "edit norms", np.round([np.linalg.norm(D1), np.linalg.norm(D2)],5),
          "mean norms", np.round([np.linalg.norm(B1[:,:-1].mean(1)),
                                  np.linalg.norm(B2[:,:-1].mean(1))],5),
          "bias edit norms", np.round([np.linalg.norm(D1[:,-1]),np.linalg.norm(D2[:,-1])],5))
    print(" fc2 means", np.round(B2[:,:-1].mean(1),5))
    print(" fc2 bias", np.round(B2[:,-1],5))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/heads.npz", A1=A1, A2=A2,
         **{f"D{l}_{j}": W[f"cand{j}_U{l}"]@W[f"cand{j}_V{l}"].T
            for l in [1,2] for j in range(10)})
