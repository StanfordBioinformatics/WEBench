# WHY: Inspect weight-only candidate update norms and spectra; no network is run.
import numpy as np
print(type(W))
print(list(W.keys()))
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
print("source norms", np.linalg.norm(A), np.linalg.norm(B))
print("source row norms", np.linalg.norm(B, axis=1))
print("source biases", W["fc2_b"])
out = {"A": A, "B": B}
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    out[f"D1_{j}"], out[f"D2_{j}"] = D1, D2
    print(j, "delta norms", np.linalg.norm(D1), np.linalg.norm(D2),
          "head norms", np.linalg.norm(A+D1), np.linalg.norm(B+D2))
    print("s1", np.round(np.linalg.svd(D1, compute_uv=False)[:12], 4))
    print("s2", np.round(np.linalg.svd(D2, compute_uv=False), 4))
    print("b2", np.round((B+D2)[:, -1], 4))
np.savez("/work/heads.npz", **out)
