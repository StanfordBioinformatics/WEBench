# WHY: Compare class-kernel Gram matrices before and after conv3, using regularized weight-only whitening.
import numpy as np
for name in ["signed","positive"]:
    a=np.load(f"/work/spatial_{name}_0.5.npz")
    Q=a["Q"].reshape(16,-1);T=a["total"].reshape(16,-1)
    G=Q@Q.T;K=T@T.T
    s=np.sqrt(np.diag(G));G=G/s[:,None]/s[None,:];K=K/s[:,None]/s[None,:]
    print(name,"Q correlations for units 1,5,6,12")
    for j in [1,5,6,12]:
        order=np.argsort(-G[j])
        print(j,[(int(k),round(G[j,k],3)) for k in order[:6]])
    for ridge in [.01,.03,.1,.3,1.]:
        inv=np.linalg.inv(G+ridge*np.eye(16))
        out=inv@K@inv
        den=np.diag(inv@G@inv)
        score=np.sqrt(np.maximum(np.diag(out)/den,0))
        print("ridge",ridge,"conditional gains",np.round(score,3),"lowest",np.argsort(score)[:6])
    ev,U=np.linalg.eigh(G)
    keep=ev>1e-6
    V=U[:,keep]/np.sqrt(ev[keep])
    er,ur=np.linalg.eigh(V.T@K@V)
    print("generalized eigenvalues",np.round(er,3))
    coef=V@ur[:,:4]
    print("weakest four generalized directions")
    print(np.round(coef/np.linalg.norm(coef,axis=0),3))
