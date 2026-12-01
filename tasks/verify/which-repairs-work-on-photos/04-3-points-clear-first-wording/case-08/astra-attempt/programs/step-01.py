# WHY: Inspect supplied weight tensors and summarize candidate edit sizes using weights only.
import numpy as np
print(type(W))
print("Keys:", list(W.keys()))
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
print("Source head norms:", np.linalg.norm(A), np.linalg.norm(B))
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    print(j, "edit norms", np.linalg.norm(D1), np.linalg.norm(D2),
          "head norms", np.linalg.norm(A+D1), np.linalg.norm(B+D2),
          "bias norms", np.linalg.norm((A+D1)[:,-1]), np.linalg.norm((B+D2)[:,-1]))
np.savez("/work/head_weights.npz", A=A, B=B,
         D1=np.stack([W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T for j in range(10)]),
         D2=np.stack([W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T for j in range(10)]))
