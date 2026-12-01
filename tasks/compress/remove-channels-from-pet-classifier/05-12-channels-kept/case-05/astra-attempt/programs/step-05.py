# WHY: Derive convolution-and-pooling weight metrics directly from the specified padding and pooling.
import numpy as np
D=np.load("/work/folded.npz")
F=D["K"].reshape(128,128,7)
A=D["A"]
M=np.load("/work/metrics.npz")
P=np.array([[float(0 <= y-r+3 < 8)/8 for r in range(7)] for y in range(8)])
Qp=P.T@P
Gp=np.einsum("icr,rs,jcs->ij",F,Qp,F,optimize=True)
Gpc=np.einsum("icr,rs,cd,jds->ij",F,Qp,M["G5"],F,optimize=True)
Qo=A.T@A
Qo=Qo/np.sqrt(np.diag(Qo)[:,None]*np.diag(Qo)[None,:])
mask=~np.eye(128,dtype=bool)
print("pooling matrix singular values",np.linalg.svd(P,compute_uv=False))
for name,G in [("pooled",Gp),("pooled-composed",Gpc)]:
    C=G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:])
    ev=np.maximum(np.linalg.eigvalsh(A@G@A.T)[::-1],0)
    print(name,"alignment",np.corrcoef(C[mask],Qo[mask])[0,1])
    print("energy rank 8,10,12,16",np.cumsum(ev)[np.array([8,10,12,16])-1]/ev.sum())
    print("correlation quantiles",np.quantile(C[mask],[0,.1,.5,.9,1]))
np.savez("/work/pool_metrics.npz",P=P,Qp=Qp,Gp=Gp,Gpc=Gpc)
