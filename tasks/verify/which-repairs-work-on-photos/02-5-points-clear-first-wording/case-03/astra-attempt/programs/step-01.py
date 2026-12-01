# WHY: Inspect supplied weight arrays and candidate edit magnitudes using weights only.
import numpy as np
print(type(W))
print(list(W.keys()))
A = np.column_stack((W["fc1_w"], W["fc1_b"]))
B = np.column_stack((W["fc2_w"], W["fc2_b"]))
print("Source norms:", np.linalg.norm(A), np.linalg.norm(B))
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    H1, H2 = A + D1, B + D2
    print(j, "edit norms", np.linalg.norm(D1), np.linalg.norm(D2),
          "head norms", np.linalg.norm(H1), np.linalg.norm(H2),
          "bias norms", np.linalg.norm(H1[:,-1]), np.linalg.norm(H2[:,-1]),
          "edit ranks", np.linalg.matrix_rank(D1), np.linalg.matrix_rank(D2))
np.savez("/work/heads.npz", A=A, B=B,
         **{f"A{j}": A + W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T for j in range(10)},
         **{f"B{j}": B + W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T for j in range(10)})
