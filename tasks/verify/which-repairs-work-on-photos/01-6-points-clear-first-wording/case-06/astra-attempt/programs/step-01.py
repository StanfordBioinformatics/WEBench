# WHY: Inspect the supplied head weights and candidate edits using weight-only norms and singular values.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
A1 = np.column_stack([W["fc1_w"], W["fc1_b"]])
A2 = np.column_stack([W["fc2_w"], W["fc2_b"]])
np.set_printoptions(precision=4, suppress=True, linewidth=160)
print("Source head norms:", np.linalg.norm(A1), np.linalg.norm(A2))
print("Source fc2 row norms:", np.linalg.norm(A2, axis=1))
print("Source fc2 biases:", A2[:, -1])
D1=[]; D2=[]
for j in range(10):
    d1=W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    d2=W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    D1.append(d1); D2.append(d2)
    print("\ncandidate", j)
    print("edit norms:", np.linalg.norm(d1), np.linalg.norm(d2))
    print("edit singular values 1:", np.linalg.svd(d1, compute_uv=False)[:13])
    print("edit singular values 2:", np.linalg.svd(d2, compute_uv=False))
    print("head norms:", np.linalg.norm(A1+d1), np.linalg.norm(A2+d2))
    print("fc2 biases:", (A2+d2)[:,-1])
    print("fc2 row norms:", np.linalg.norm(A2+d2,axis=1))
np.savez("/work/heads.npz", A1=A1, A2=A2, D1=np.array(D1), D2=np.array(D2))
