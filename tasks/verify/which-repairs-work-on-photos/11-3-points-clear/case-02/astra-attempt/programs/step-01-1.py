# WHY: Inspect the supplied weight arrays and candidate update sizes without evaluating any network.
import numpy as np
print(type(W))
print(list(W.keys()))
A1 = np.column_stack((W["fc1_w"], W["fc1_b"]))
A2 = np.column_stack((W["fc2_w"], W["fc2_b"]))
print("source head norms", np.linalg.norm(A1), np.linalg.norm(A2))
D1, D2 = [], []
for j in range(10):
    d1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    d2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    D1.append(d1); D2.append(d2)
    print(j, "update norms", np.linalg.norm(d1), np.linalg.norm(d2),
          "head norms", np.linalg.norm(A1+d1), np.linalg.norm(A2+d2),
          "update singular values", np.round(np.linalg.svd(d1, compute_uv=False)[:12],4),
          np.round(np.linalg.svd(d2, compute_uv=False),4))
np.savez("/work/head_analysis.npz", A1=A1, A2=A2, D1=np.array(D1), D2=np.array(D2))
