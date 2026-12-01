# WHY: Inspect weight-only norms and singular values of the ten candidate edits.
import numpy as np
print("W type:", type(W))
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
print("Source head norms:", np.linalg.norm(A), np.linalg.norm(B))
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    print(j, "edit norms", np.round([np.linalg.norm(D1), np.linalg.norm(D2)], 5),
          "head norms", np.round([np.linalg.norm(A+D1), np.linalg.norm(B+D2)], 5))
    print("  s1", np.round(np.linalg.svd(D1, compute_uv=False)[:14], 5))
    print("  s2", np.round(np.linalg.svd(D2, compute_uv=False), 5))
np.savez("/work/heads.npz", A=A, B=B,
         D1=np.stack([W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T for j in range(10)]),
         D2=np.stack([W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T for j in range(10)]))
