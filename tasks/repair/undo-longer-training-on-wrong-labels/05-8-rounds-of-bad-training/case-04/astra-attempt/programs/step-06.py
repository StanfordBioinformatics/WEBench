# WHY: Compare Gram matrices of adjacent weight tensors to assess whether the frozen trunk supports an fc1 correction.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
A=W["fc1_w"]
C=W["conv6_w"].reshape(128,-1)
D=W["conv6_w"].sum(axis=2).reshape(128,-1)
u,s,v=np.linalg.svd(A,full_matrices=False)
mask=~np.eye(128,dtype=bool)
def cosgram(X):
    G=X@X.T
    return G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
for name,X in [("conv6_flat",C),("conv6_spatialsum",D)]:
    G=X@X.T
    e,Q=np.linalg.eigh(G); e=e[::-1]; Q=Q[:,::-1]
    Gn=cosgram(X); Hn=cosgram(A.T)
    print(name,"norm quantiles",np.quantile(np.linalg.norm(X,axis=1),[0,.1,.5,.9,1]))
    print("top eigenvalues",e[:20])
    print("Gram offdiag correlation",np.corrcoef(Gn[mask],Hn[mask])[0,1])
    print("fc1 right-subspace overlap at k")
    for k in [5,8,11,16,32]:
        print(k,np.linalg.norm(v[:k]@Q[:,:k])**2/k)
    print("trunk Gram diagonal along fc1 right singular vectors",np.diag(v@G@v.T)[:20])
print("fc1 col norms / conv6 biases / q correlations\n",
      np.corrcoef(np.stack([np.linalg.norm(A,axis=0),np.linalg.norm(C,axis=1),np.linalg.norm(D,axis=1),W["conv6_b"],W["attn_q"]])))
