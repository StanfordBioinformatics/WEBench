# WHY: Compare source and candidate head weights using only matrix products and norms.
import numpy as np
print(type(W))
print(list(W.keys()))
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
print("Source head norms:", np.linalg.norm(A), np.linalg.norm(B))
print("Source output biases:", W["fc2_b"])
print("Source output row norms:", np.linalg.norm(B, axis=1))
D1 = np.stack([W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T for j in range(10)])
D2 = np.stack([W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T for j in range(10)])
for j in range(10):
    print(j, "edit norms", np.linalg.norm(D1[j]), np.linalg.norm(D2[j]),
          "head norms", np.linalg.norm(A+D1[j]), np.linalg.norm(B+D2[j]),
          "bias", np.round((B+D2[j])[:,-1],4))
np.savez("/work/head_analysis.npz", A=A, B=B, D1=D1, D2=D2)
