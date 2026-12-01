# WHY: Inspect candidate edit norms and spectra using only supplied weights.
import numpy as np
print(type(W))
print(list(W.keys()))
A = np.column_stack((W["fc1_w"], W["fc1_b"]))
B = np.column_stack((W["fc2_w"], W["fc2_b"]))
print("Source head norms:", np.linalg.norm(A), np.linalg.norm(B))
D1 = np.stack([W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T for j in range(10)])
D2 = np.stack([W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T for j in range(10)])
for j in range(10):
    print(j, "edit norms", np.linalg.norm(D1[j]), np.linalg.norm(D2[j]),
          "repaired norms", np.linalg.norm(A+D1[j]), np.linalg.norm(B+D2[j]),
          "singular values",
          np.round(np.linalg.svd(D1[j], compute_uv=False)[:12],3),
          np.round(np.linalg.svd(D2[j], compute_uv=False),3))
np.savez("/work/heads.npz", A=A, B=B, D1=D1, D2=D2)
