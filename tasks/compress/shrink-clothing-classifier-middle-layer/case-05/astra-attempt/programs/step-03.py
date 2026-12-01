# WHY: Compute weight-only reconstruction metrics from filter geometry and inspect their scales.
import numpy as np
from scipy.special import ndtr
w=np.load("/work/source_weights.npz")
F,M,O=w["W1"],w["W2"],w["W3"]
Oc=O-O.mean(axis=0,keepdims=True)
H=Oc.T@Oc
xy=np.stack(np.meshgrid(np.arange(28),np.arange(28),indexing="ij"),axis=-1).reshape(-1,2)
d2=((xy[:,None,:]-xy[None,:,:])**2).sum(axis=2)
def geometry(G):
    d=np.sqrt(np.maximum(np.diag(G),1e-15))
    R=np.clip(G/np.outer(d,d),-1,1)
    C=np.outer(d,d)*(np.sqrt(np.maximum(1-R*R,0))+(np.pi-np.arccos(R))*R-1)/(2*np.pi)
    mu=d/np.sqrt(2*np.pi)
    C=(C+C.T)/2
    return C,mu
for length in [0,1,2,4]:
    G=F@F.T if length==0 else F@np.exp(-d2/(2*length**2))@F.T
    C,mu=geometry(G)
    S=M@C@M.T
    offset=M@mu+w["b2"]  # Affine weight operator applied to a weight-derived norm direction.
    p=ndtr(offset/np.sqrt(np.maximum(np.diag(S),1e-15)))
    root_eig,U=np.linalg.eigh(C)
    Cr=(U*np.sqrt(np.maximum(root_eig,1e-12)))@U.T
    s=np.linalg.svd(M@Cr,compute_uv=False)
    print("length",length)
    print("first-layer rownorm quantiles",np.round(np.quantile(np.sqrt(np.diag(G)),[0,.25,.5,.75,1]),3))
    print("angular metric spectrum",np.round(np.linalg.eigvalsh(C)[-12:][::-1],3))
    print("rank6 weighted W2 energy",np.sum(s[:6]**2)/np.sum(s**2))
    print("bias-aware metric diagonal quantiles",np.round(np.quantile(p,[0,.1,.25,.5,.75,.9,1]),3))
print("output diagonal metric range",np.quantile(np.diag(H),[0,.25,.5,.75,1]))
