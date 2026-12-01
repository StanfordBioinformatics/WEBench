# WHY: Examine per-unit weight structure and repeated input/gate signatures; all computations use weights only.
import numpy as np
from scipy.spatial.distance import cdist
S=np.load("/work/sources.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for p in ["A","B"]:
    I=S[p+"_W_ih"].reshape(3,64,8); R=S[p+"_W_hh"].reshape(3,64,64)
    bi=S[p+"_b_ih"].reshape(3,64); bh=S[p+"_b_hh"].reshape(3,64)
    V=S[p+"_V"]
    print("\n",p)
    print("unit, input norms(r,z,n), recurrent row norms(r,z,n), recurrent col norm, readout norm")
    print(np.column_stack([np.arange(64),np.linalg.norm(I,axis=2).T,np.linalg.norm(R,axis=2).T,
                          np.linalg.norm(R,axis=(0,1)),np.linalg.norm(V,axis=0)]))
    print("nonzero input counts",np.count_nonzero(I,axis=2))
    # A signed hidden-unit symmetry preserves r,z and negates candidate weights/biases.
    f=np.concatenate([I.transpose(1,0,2).reshape(64,-1),bi.T,bh.T],axis=1)
    d=cdist(f,f); np.fill_diagonal(d,np.inf)
    print("nearest unsigned signature distances",np.sort(d.min(axis=1)))
    print("biases",np.column_stack([bi.T,bh.T]))
print("Input support same across networks:",np.array_equal(S["A_W_ih"]==0,S["B_W_ih"]==0))
print("Recurrent support same:",np.array_equal(S["A_W_hh"]==0,S["B_W_hh"]==0))
