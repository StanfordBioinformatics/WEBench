# WHY: Inspect supplied camera responses and weight statistics to design an analytic first-layer correction.
import numpy as np
import os

print("W type:", type(W))
print("keys:", list(W.keys()))
C = np.asarray(W["cam_resp"])
np.set_printoptions(precision=7, suppress=True, linewidth=150)
print("Camera responses:\n", C)
for a in range(2):
    for b in range(2):
        M = C[a,b]
        print("site", a,b, "rank", np.linalg.matrix_rank(M),
              "singular values", np.linalg.svd(M, compute_uv=False),
              "row sums", M.sum(axis=1))
V = np.asarray(W["conv1_w"])
print("conv1 Frobenius norm:", np.linalg.norm(V))
print("conv1 channel Gram:\n", np.einsum('ocab,odab->cd',V,V))
print("conv1 spatial Gram:\n", V.transpose(0,2,3,1).reshape(96,4,3).transpose(1,0,2).reshape(4,-1) @ V.transpose(0,2,3,1).reshape(96,4,3).transpose(1,0,2).reshape(4,-1).T)
os.makedirs("/work", exist_ok=True)
np.savez("/work/source_arrays.npz", **{k: np.asarray(v,dtype=np.float64) for k,v in W.items()})
