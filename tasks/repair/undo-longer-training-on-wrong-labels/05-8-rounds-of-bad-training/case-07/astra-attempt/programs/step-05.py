# WHY: Analyze residual class-weight directions after removing coarse-label directions, using only supplied weight geometry.
import numpy as np
W=np.load("/work/source_weights.npz")
A=W["fc1_w"]; B=W["fc2_w"]; C=W["conv6_w"].reshape(128,-1)
missing=[0,5,6,4,8,11]; active=[1,2,3,7,9,10]
uc,sc,_=np.linalg.svd(C,full_matrices=False)
ua,sa,_=np.linalg.svd(A,full_matrices=False)
np.set_printoptions(precision=4,suppress=True,linewidth=160)
def basis(X):
    u,s,v=np.linalg.svd(X,full_matrices=False)
    return u[:,s>1e-10]
for typ in ["trunk","head"]:
    for rank in [10,11,12,16,24,48,128]:
        T=basis(A@uc[:,:rank]) if typ=="trunk" else ua[:,:rank]
        Z=B@T
        coarse=Z[active]
        _,sco,V=np.linalg.svd(coarse,full_matrices=False)
        R=Z[missing]@(np.eye(T.shape[1])-V.T@V)
        RH=R@T.T
        print(typ,rank,"common norm",np.linalg.norm(Z.mean(0)),
              "residual singulars",np.linalg.svd(R,compute_uv=False),
              "A residual singulars",np.linalg.svd(RH@A,compute_uv=False))
        if rank in [12,24]:
            print("residual means",RH.mean(1),"norms",np.linalg.norm(RH,axis=1))
            print("residual A corr\n",np.corrcoef(RH@A))
# Weight-only estimates of a constant hidden direction, for comparison.
H=A@uc[:,:12]
print("top trunk subspace hidden-row norm quantiles",np.quantile(np.linalg.norm(H,axis=1),[0,.25,.5,.75,1]))
print("coarse B correlation with ones/row norms", np.corrcoef(np.vstack([B, np.ones(128)+1e-9*np.arange(128), np.linalg.norm(A,axis=1), np.linalg.norm(H,axis=1)]))[:12,12:])
