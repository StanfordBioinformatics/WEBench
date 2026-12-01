# WHY: Compare weight-space metrics, including the composition with conv5; no network execution.
import numpy as np
D=np.load("/work/folded.npz")
F=D["K"].reshape(128,128,7)
A=D["A"]; B=D["B"]
L=np.asarray(W["conv5_w"],dtype=np.float64).reshape(128,-1)
L*= (W["bn5_gamma"]/np.sqrt(W["bn5_var"]+1e-5))[:,None]
G5=L@L.T
G0=np.einsum("icr,jcr->ij",F,F)
Gc=np.einsum("icr,cd,jdr->ij",F,G5,F,optimize=True)
Q=A.T@A
Q/=np.sqrt(np.diag(Q)[:,None]*np.diag(Q)[None,:])
mask=~np.eye(128,dtype=bool)
for name,G in [("raw",G0),("composed",Gc)]:
    C=G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:])
    print(name, "alignment",np.corrcoef(C[mask],Q[mask])[0,1],
          "cosine quantiles",np.quantile(C[mask],[0,.1,.5,.9,1]))
    ev=np.linalg.eigvalsh(A@G@A.T)[::-1]
    print("composed energy ranks 8,10,12,16",np.cumsum(ev)[np.array([8,10,12,16])-1]/ev.sum())
    print("squared-norm / BN6 gamma^2 quantiles",
          np.quantile(np.diag(G)/np.asarray(W["bn6_gamma"])**2,[0,.1,.5,.9,1]))
print("conv5 singular values",np.round(np.linalg.svd(L,compute_uv=False)[:30],4))
# Save the metrics as weight-derived matrices for subsequent decomposition.
np.savez("/work/metrics.npz",G0=G0,Gc=Gc,G5=G5)
