# WHY: Inspect supplied weight matrices and candidate edit magnitudes and spectra; no network is evaluated.
import numpy as np
print(type(W))
print(list(W.keys()))
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
print("source head norms", np.linalg.norm(A), np.linalg.norm(B))
print("source biases", W["fc1_b"], W["fc2_b"])
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    print(j, "norms", np.linalg.norm(D1), np.linalg.norm(D2),
          "result norms", np.linalg.norm(A+D1), np.linalg.norm(B+D2))
    print("sv1", np.round(np.linalg.svd(D1,compute_uv=False)[:12],5))
    print("sv2", np.round(np.linalg.svd(D2,compute_uv=False),5))
    print("bias2", np.round((B+D2)[:,-1],5))
