# WHY: Inspect supplied weight arrays and candidate edit magnitudes, without running any network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
A1 = np.column_stack([W["fc1_w"], W["fc1_b"]])
A2 = np.column_stack([W["fc2_w"], W["fc2_b"]])
print("source head norms", np.linalg.norm(A1), np.linalg.norm(A2))
D1 = np.stack([W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T for j in range(10)])
D2 = np.stack([W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T for j in range(10)])
np.savez("/work/heads.npz", A1=A1, A2=A2, D1=D1, D2=D2)
for j in range(10):
    B1, B2 = A1+D1[j], A2+D2[j]
    print(j, "delta norms", np.linalg.norm(D1[j]), np.linalg.norm(D2[j]),
          "new norms", np.linalg.norm(B1), np.linalg.norm(B2),
          "biases1", (B1[:,-1].min(), B1[:,-1].max()),
          "biases2", np.round(B2[:,-1], 3))
