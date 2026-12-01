# WHY: Inspect supplied weights and compare candidate edit sizes and head spectra.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
A1 = np.column_stack([W["fc1_w"], W["fc1_b"]])
A2 = np.column_stack([W["fc2_w"], W["fc2_b"]])
print("Source norms", np.linalg.norm(A1), np.linalg.norm(A2))
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    B1, B2 = A1 + D1, A2 + D2
    print(j, "edit norms", np.round([np.linalg.norm(D1),np.linalg.norm(D2)],4),
          "head norms", np.round([np.linalg.norm(B1),np.linalg.norm(B2)],4),
          "D1 sv", np.round(np.linalg.svd(D1,compute_uv=False)[:12],3),
          "D2 sv", np.round(np.linalg.svd(D2,compute_uv=False)[:12],3))
np.savez("/work/heads.npz", A1=A1, A2=A2,
         B1=np.stack([A1+W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T for j in range(10)]),
         B2=np.stack([A2+W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T for j in range(10)]))
