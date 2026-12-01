# WHY: Construct the population-error-minimizing rank-12 output projection using the recovered moments, and measure its analytic error.
import sys
sys.path.insert(0,"/work")
import numpy as np
from momentlib import Law
law=Law(W)
C=law.hcov(np.load("/work/covcoord.npy"),128)
d=W["g2"]/np.sqrt(W["v2"])
L=d[:,None]*W["W2"]
G=L@C@L.T
G=(G+G.T)/2
e,Q=np.linalg.eigh(G)
r=int(W["rank"][0])
Q=Q[:,-r:]
U=Q/d[:,None]
V=Q.T@L
b=W["b2"]+(W["W2"]-U@V)@law.hmean
np.savez("/work/answer.npz",U=U,V=V,b=b)
R=L-d[:,None]*(U@V)
loss=np.sum((R@C)*R)
print("population residual, centered total, ratio",loss,np.trace(G),loss/np.trace(G))
print("tail sum ratio, gate",sum(e[:-r])/sum(e),W["gate"][0])
print("largest eigenvalues, decreasing",e[-1:-21:-1])
print("mean bias correction verification",np.max(abs(b+(U@V)@law.hmean-W["m2"])))
print("maximum absolute U,V,b",*(abs(x).max() for x in (U,V,b)))
