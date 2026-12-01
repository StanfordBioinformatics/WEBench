# WHY: Inspect supplied arrays and candidate update magnitudes using weights only.
import numpy as np
print(type(W))
print(list(W.keys()))
A1=np.column_stack((W["fc1_w"], W["fc1_b"]))
A2=np.column_stack((W["fc2_w"], W["fc2_b"]))
print("Source norms:", np.linalg.norm(A1), np.linalg.norm(A2))
for j in range(10):
    D1=W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T
    D2=W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T
    print(j, "update norms", np.linalg.norm(D1),np.linalg.norm(D2),
          "bias update",np.linalg.norm(D1[:,-1]),np.linalg.norm(D2[:,-1]),
          "head norms",np.linalg.norm(A1+D1),np.linalg.norm(A2+D2))
    print(" singular values",np.round(np.linalg.svd(D1,compute_uv=False)[:13],4),
          np.round(np.linalg.svd(D2,compute_uv=False),4))
np.savez("/work/heads.npz", A1=A1,A2=A2,
         **{f"D{k}_{j}":W[f"cand{j}_U{k}"]@W[f"cand{j}_V{k}"].T
            for j in range(10) for k in (1,2)})
