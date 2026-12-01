# WHY: Inspect source-head and candidate-edit norms and singular values using weights only.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
A1 = np.column_stack([W["fc1_w"], W["fc1_b"]])
A2 = np.column_stack([W["fc2_w"], W["fc2_b"]])
np.set_printoptions(precision=4, suppress=True)
print("source norms:", np.linalg.norm(A1), np.linalg.norm(A2))
for layer, A in [(1,A1),(2,A2)]:
    print("layer",layer,"source singular values:", np.linalg.svd(A,compute_uv=False)[:16])
    for j in range(10):
        D = W[f"cand{j}_U{layer}"] @ W[f"cand{j}_V{layer}"].T
        B = A+D
        print(j,"delta norm",np.linalg.norm(D),"new norm",np.linalg.norm(B),
              "delta sv",np.linalg.svd(D,compute_uv=False)[:12])
Path("/work").mkdir(exist_ok=True)
np.savez("/work/heads.npz", A1=A1,A2=A2,
         **{f"D{l}_{j}": W[f"cand{j}_U{l}"]@W[f"cand{j}_V{l}"].T for l in (1,2) for j in range(10)})
