# WHY: Construct the population-optimal rank-12 affine map by projecting the normalized, centered second-layer outputs onto their principal subspace.
import numpy as np, sys
sys.path.insert(0,"/work")
from moments import Moments
M=Moments(W); theta=np.load("/work/cross.npy"); _,C=M.full(theta)
d=W["g2"]/np.sqrt(W["v2"])
A=d[:,None]*W["W2"]
K=A@C@A.T
K=(K+K.T)*.5
lam,Q=np.linalg.eigh(K)
r=int(W["rank"][0]); Q=Q[:,-r:]
U=Q/d[:,None]
V=Q.T@A
b=W["b2"]+(W["W2"]-U@V)@M.mean
np.savez("/work/answer.npz",U=U,V=V,b=b)
print("top output covariance eigenvalues",lam[-1:-17:-1])
print("population variance normalized-output total",np.trace(K))
print("analytic relative squared error",lam[:-r].sum()/lam.sum(),"gate",W["gate"][0])
print("max abs U,V,b",*[abs(t).max() for t in (U,V,b)])
