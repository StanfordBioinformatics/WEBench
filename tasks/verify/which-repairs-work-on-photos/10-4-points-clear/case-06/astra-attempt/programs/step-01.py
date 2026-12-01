# WHY: Inspect supplied weight arrays and candidate edit magnitudes without running any network.
import numpy as np
from pathlib import Path

print("W type:", type(W))
print("keys:", list(W.keys()))
A = np.column_stack((W["fc1_w"], W["fc1_b"]))
B = np.column_stack((W["fc2_w"], W["fc2_b"]))
print("source head norms:", np.linalg.norm(A), np.linalg.norm(B))
print("source biases:", W["fc1_b"], W["fc2_b"])
for j in range(10):
    dA = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    dB = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    print(j, "edit norms", np.linalg.norm(dA), np.linalg.norm(dB),
          "head norms", np.linalg.norm(A+dA), np.linalg.norm(B+dB),
          "bias2", np.round((B+dB)[:,-1],4))
np.savez("/work/head_analysis.npz", A=A, B=B,
         dA=np.stack([W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T for j in range(10)]),
         dB=np.stack([W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T for j in range(10)]))
