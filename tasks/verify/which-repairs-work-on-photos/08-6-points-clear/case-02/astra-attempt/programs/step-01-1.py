# WHY: Inspect supplied weight tensors and candidate edit magnitudes using weights only.
import numpy as np
print(type(W))
print(list(W.keys()))
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
print("source norms", np.linalg.norm(A), np.linalg.norm(B))
print("source fc2 biases", B[:,-1])
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    print(j, "edit norms", np.linalg.norm(D1), np.linalg.norm(D2),
          "new norms", np.linalg.norm(A+D1), np.linalg.norm(B+D2),
          "edit ranks", np.linalg.matrix_rank(D1, tol=1e-7), np.linalg.matrix_rank(D2, tol=1e-7))
    print(" bias", np.round((B+D2)[:,-1],4))
