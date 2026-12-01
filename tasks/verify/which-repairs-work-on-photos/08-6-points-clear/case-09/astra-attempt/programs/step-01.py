# WHY: Inspect only supplied weight arrays and low-rank update statistics; no network is run.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
A = np.column_stack((W["fc1_w"], W["fc1_b"]))
B = np.column_stack((W["fc2_w"], W["fc2_b"]))
D1 = np.stack([W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T for j in range(10)])
D2 = np.stack([W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T for j in range(10)])
np.savez("/work/heads.npz", A=A, B=B, D1=D1, D2=D2)
print("source norms", np.linalg.norm(A), np.linalg.norm(B))
print("source fc1 bias", np.round(A[:,-1],3))
print("source fc2 bias", np.round(B[:,-1],3))
print("mislabel matrix\n",W["mislabel_matrix"])
for j in range(10):
    print("CAND", j, "delta norms", np.round([np.linalg.norm(D1[j]), np.linalg.norm(D2[j])],4),
          "head norms", np.round([np.linalg.norm(A+D1[j]), np.linalg.norm(B+D2[j])],4))
    print(" delta1 sv", np.round(np.linalg.svd(D1[j],compute_uv=False)[:14],4))
    print(" delta2 sv", np.round(np.linalg.svd(D2[j],compute_uv=False),4))
    print(" output row norms", np.round(np.linalg.norm(B+D2[j], axis=1),3),
          "bias", np.round((B+D2[j])[:,-1],3))
