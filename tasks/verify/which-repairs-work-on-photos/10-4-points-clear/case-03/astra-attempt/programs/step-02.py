# WHY: Inspect supplied weight arrays and candidate update magnitudes using weights only.
import numpy as np
print(type(W))
print(list(W.keys()))
A1 = np.column_stack([W["fc1_w"], W["fc1_b"]])
A2 = np.column_stack([W["fc2_w"], W["fc2_b"]])
print("Head shapes/norms", A1.shape, np.linalg.norm(A1), A2.shape, np.linalg.norm(A2))
print("mislabel_matrix\n", W["mislabel_matrix"])
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    print(j, "update norms", np.linalg.norm(D1), np.linalg.norm(D2),
          "new head norms", np.linalg.norm(A1+D1), np.linalg.norm(A2+D2),
          "update singular values", np.round(np.linalg.svd(D1, compute_uv=False)[:12],3),
          np.round(np.linalg.svd(D2, compute_uv=False),3))
np.savez("/work/heads.npz", A1=A1, A2=A2,
         D1=np.stack([W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T for j in range(10)]),
         D2=np.stack([W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T for j in range(10)]))
