# WHY: Analyze weight sparsity, ranks, and signed row similarities; no network evaluation.
import numpy as np
from scipy.spatial.distance import cdist
D=np.load("/work/sources.npz")
np.set_printoptions(precision=5,suppress=True,linewidth=160)
for p in ["A","B"]:
    I=D[p+"_W_ih"].reshape(3,64,8); R=D[p+"_W_hh"].reshape(3,64,64)
    bi=D[p+"_b_ih"].reshape(3,64); bh=D[p+"_b_hh"].reshape(3,64)
    print("\n",p)
    print("input nonzeros by channel",np.count_nonzero(I,axis=(0,1)))
    print("input nonzeros by unit",np.count_nonzero(I,axis=(0,2)))
    print("recurrent nonzeros by row",np.count_nonzero(R,axis=(0,2)))
    print("recurrent nonzeros by col",np.count_nonzero(R,axis=(0,1)))
    print("input row norms",np.linalg.norm(I,axis=2))
    print("input+bias joint singular values",np.linalg.svd(np.concatenate([I.transpose(1,0,2).reshape(64,-1),bi.T,bh.T],axis=1),compute_uv=False))
    # Gates r,z invariant under hidden sign; candidate rows reverse under sign.
    F=np.concatenate([I[0],I[1],(bi+bh)[:2].T],axis=1)
    dist=cdist(F,F); np.fill_diagonal(dist,np.inf)
    print("nearest r,z input+bias distance",np.sort(dist.min(axis=1)))
    print("nearest neighbors",dist.argmin(axis=1))
    print("b_ih",bi)
    print("b_hh",bh)
