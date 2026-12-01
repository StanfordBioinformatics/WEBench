# WHY: Derive a closed-form, weight-only Gram-preserving projection with fixed RGB DC sums.
import numpy as np
from scipy.linalg import null_space

z=np.load("/work/source_weights.npz")
d=np.load("/work/projection_diagnostics.npz")
w=z["conv1_w"].reshape(32,45)
idx=d["idx"]
D=np.kron(np.eye(3),np.ones((1,9)))
dc=w.reshape(32,3,15).sum(axis=2)
importance=np.sum(z["conv2_w"]**2,axis=(0,2,3))
importance/=np.mean(importance)
s=np.sqrt(importance)
out={}
for border in [0.,.5,1.]:
    C=np.kron(d["rgb"],d["Csp"]*((1-border)+border*d["mask"]))
    Css=C[np.ix_(idx,idx)]
    Cbs=C[:,idx]
    invD=np.linalg.solve(Css,D.T)
    base=dc@np.linalg.inv(D@invD)@invD.T
    proj=d[f"projection_{border}"].reshape(32,27)
    Z=null_space(D)
    lam,V=np.linalg.eigh(Z.T@Css@Z)
    Z=Z@V@np.diag(1/np.sqrt(lam))
    Q=(proj-base)@Css@Z
    G=w@C@w.T
    Gb=base@Css@base.T
    R=(G-Gb)*s[:,None]*s[None,:]
    ev,U=np.linalg.eigh((R+R.T)/2)
    order=np.argsort(ev)[::-1][:24]
    H=U[:,order]*np.sqrt(np.maximum(ev[order],0))[None,:]
    a,_,bt=np.linalg.svd(H.T@(s[:,None]*Q),full_matrices=False)
    Qgram=(H@(a@bt))/s[:,None]
    gram=base+Qgram@Z.T
    out[f"gram_{border}"]=gram.reshape(32,3,3,3)
    print("\nBoundary weight",border,"negative residual eigenvalues",np.round(ev[ev<0],5))
    for t in [0.,.25,.5,.75,1.]:
        wt=base+((1-t)*Q+t*Qgram)@Z.T
        # Restore each spectral norm without changing DC constraints.
        q=wt-base
        eq=np.einsum("oi,ij,oj->o",q,Css,q)
        eb=np.diag(Gb); es=np.diag(G)
        gain=np.sqrt(np.maximum(es-eb,0)/np.maximum(eq,1e-20))
        gain=np.maximum(gain,1.)
        wt=base+q*gain[:,None]
        Gn=wt@Css@wt.T
        sd=np.sqrt(es)
        gramerr=np.linalg.norm((Gn-G)/sd[:,None]/sd[None,:],"fro")/32
        err=es+np.diag(Gn)-2*np.einsum("oi,ij,oj->o",w,Cbs,wt)
        weighted=np.sum(importance*err)/np.sum(importance*es)
        xmoment=np.sum(wt.reshape(32,3,3,3)[30],axis=0)@np.arange(-1,2)
        print("blend",t,"Gram RMSE",round(gramerr,5),
              "weighted spectral error",round(float(weighted),5),
              "filter30 x moment",round(float(xmoment.sum()),4),
              "max coefficient",round(float(np.max(np.abs(wt))),4))
        out[f"blend_{border}_{t}"]=wt.reshape(32,3,3,3)
np.savez("/work/gram_projection_diagnostics.npz",**out)
