# WHY: Construct and inspect Gram matrices from weights and fixed spatial operators, not network evaluations.
import numpy as np
from scipy.linalg import eigh
w=np.load("/work/source_weights.npz")
F,M,C=w["W1"],w["W2"],w["W3"]
C=C-C.mean(0)
d=np.arange(28)
grams={}
for ell in [0,1,2,3,4]:
    if ell==0:
        Q=F@F.T
    else:
        T=np.exp(-((d[:,None]-d[None,:])**2)/(2*ell**2))
        # A fixed spatial operator acting on the weight images.
        Fs=np.einsum("ia,nab,bj->nij",T,F.reshape(128,28,28),T,optimize=True)
        Q=F@Fs.reshape(128,784).T
    norms=np.sqrt(np.maximum(np.diag(Q),1e-12))
    rho=np.clip(Q/np.outer(norms,norms),-1,1)
    # PSD angular Gram transform, computed solely from weight inner products.
    K=(np.sqrt(np.maximum(0,1-rho*rho))+(np.pi-np.arccos(rho))*rho)*np.outer(norms,norms)/(2*np.pi)
    v=norms/np.sqrt(2*np.pi)
    S=K-np.outer(v,v)
    grams[f"Q{ell}"]=Q
    grams[f"K{ell}"]=K
    grams[f"S{ell}"]=S
    grams[f"v{ell}"]=v
    ev=np.linalg.eigvalsh(K)
    print("length",ell,"norm direction range",np.percentile(v,[0,25,50,75,100]),
          "top6 Gram fraction",ev[-6:].sum()/ev.sum())
    for kind,R in [("Q",Q),("K",K),("S",S)]:
        e,U=eigh(R)
        Rs=(U*np.sqrt(np.maximum(e,1e-10)))@U.T
        sv=np.linalg.svd(M@Rs,compute_uv=False)
        so=np.linalg.svd(C@M@Rs,compute_uv=False)
        print(kind, "layer rank6 fraction",np.sum(sv[:6]**2)/np.sum(sv**2),
              "output product rank6 fraction",np.sum(so[:6]**2)/np.sum(so**2))
np.savez("/work/weight_grams.npz",**grams)
