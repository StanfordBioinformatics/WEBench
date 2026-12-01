# WHY: Identify exact sparsity, repeated gate rows, and weight-space ranks to derive a structural compression.
import numpy as np
from scipy.spatial.distance import cdist
D=np.load("/work/sources.npz")
for p in ["A","B"]:
    I=D[p+"_W_ih"].reshape(3,64,8)
    R=D[p+"_W_hh"].reshape(3,64,64)
    bi=D[p+"_b_ih"].reshape(3,64); bh=D[p+"_b_hh"].reshape(3,64)
    V=D[p+"_V"]
    print("\nSOURCE",p)
    for g in range(3):
        print("gate",g,"input nnz/row",np.count_nonzero(I[g],axis=1).tolist())
        print(" recurrent nnz/row",np.count_nonzero(R[g],axis=1).tolist())
        print(" recurrent nnz/col",np.count_nonzero(R[g],axis=0).tolist())
        print(" singular values",np.round(np.linalg.svd(R[g],compute_uv=False),6))
    print("Input norms",np.round(np.linalg.norm(I,axis=(0,2)),4))
    print("Output col norms",np.round(np.linalg.norm(V,axis=0),4))
    print("Input singular values",np.linalg.svd(I.reshape(192,8),compute_uv=False))
    F=np.concatenate([I[0],I[1],bi[:2].T,bh[:2].T],axis=1)
    dist=cdist(F,F)
    np.fill_diagonal(dist,np.inf)
    print("Nearest reset/update input+bias distances",np.round(np.min(dist,axis=1),6))
    print("Nearest reset/update indices",np.argmin(dist,axis=1))
