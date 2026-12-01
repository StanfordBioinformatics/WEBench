# WHY: Inspect only supplied weight tensors and candidate update matrices.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("Keys:", list(W.keys()))
A = np.column_stack((W["fc1_w"], W["fc1_b"]))
B = np.column_stack((W["fc2_w"], W["fc2_b"]))
D1 = np.array([W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T for j in range(10)])
D2 = np.array([W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T for j in range(10)])
np.savez("/work/heads.npz", A=A, B=B, D1=D1, D2=D2)
print("Source head norms:", np.linalg.norm(A), np.linalg.norm(B))
print("Mislabel matrix:\n", W["mislabel_matrix"])
for j in range(10):
    print("\nCandidate", j)
    print("Edit norms:", np.linalg.norm(D1[j]), np.linalg.norm(D2[j]))
    print("Edited head norms:", np.linalg.norm(A+D1[j]), np.linalg.norm(B+D2[j]))
    print("D1 singular values:", np.round(np.linalg.svd(D1[j],compute_uv=False)[:14],4))
    print("D2 singular values:", np.round(np.linalg.svd(D2[j],compute_uv=False),4))
    print("Final fc2 row norms:", np.round(np.linalg.norm(B+D2[j],axis=1),3))
    print("Final fc2 biases:", np.round((B+D2[j])[:,-1],3))
