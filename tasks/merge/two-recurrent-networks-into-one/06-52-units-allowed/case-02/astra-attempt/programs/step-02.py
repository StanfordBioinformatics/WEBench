# WHY: Identify structural unit classes and possible duplicated/signed hidden coordinates from weights.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
D=np.load("/work/sources.npz")
for p in ["A","B"]:
    I=D[p+"_W_ih"].reshape(3,64,8)
    R=D[p+"_W_hh"].reshape(3,64,64)
    bi=D[p+"_b_ih"].reshape(3,64)
    bh=D[p+"_b_hh"].reshape(3,64)
    V=D[p+"_V"]
    print("\n",p,"unit: input-nonzero-counts; recurrent-nonzero-counts; input norms; recurrent row norms; output norm; biases (ir,iz,in,hr,hz,hn)")
    for j in range(64):
        print(j, np.count_nonzero(I[:,j],axis=1),np.count_nonzero(R[:,j],axis=1),
              np.round(np.linalg.norm(I[:,j],axis=1),3),
              np.round(np.linalg.norm(R[:,j],axis=1),3),
              round(np.linalg.norm(V[:,j]),3), np.round(np.r_[bi[:,j],bh[:,j]],5))
    print("input column norms",np.linalg.norm(I,axis=(0,1)))
    # Input-and-bias signatures invariant to a sign flip of a hidden coordinate.
    feat=np.concatenate([I[0], I[1], bi[0,:,None]+bh[0,:,None],
                         bi[1,:,None]+bh[1,:,None]],axis=1)
    ds=np.linalg.norm(feat[:,None,:]-feat[None,:,:],axis=2)
    np.fill_diagonal(ds,np.inf)
    print("nearest gate-only signatures:")
    print([(j,int(np.argmin(ds[j])),round(np.min(ds[j]),7)) for j in range(64)])
