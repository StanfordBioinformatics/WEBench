# WHY: Inspect supplied weight arrays and candidate-update norms using only weight algebra.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("source head norms:", np.linalg.norm(A), np.linalg.norm(B))
print("source biases:", A[:,-1], B[:,-1])
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    print(j, "delta norms", np.linalg.norm(D1), np.linalg.norm(D2),
          "head norms", np.linalg.norm(A+D1), np.linalg.norm(B+D2),
          "delta ranks", np.linalg.matrix_rank(D1, tol=1e-7), np.linalg.matrix_rank(D2, tol=1e-7),
          "fc2 bias", (B+D2)[:,-1])
