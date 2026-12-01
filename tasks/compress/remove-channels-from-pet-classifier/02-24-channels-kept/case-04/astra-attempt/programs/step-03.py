# WHY: Compare weight-only geometries for compression; all products are between stored weight tensors.
import numpy as np
W=np.load("/work/source_weights.npz")
D=np.load("/work/folded.npz")
F=D["F"]; A=D["A"]
B=W["fc2_w"].astype(float)
H=B.T@B+np.diag(np.sum(B*B,axis=0))
H*=128/np.trace(H)
def corr(G):
    return G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
CA=corr(A.T@A)
CAH=corr(A.T@H@A)
mask=np.triu(np.ones((128,128),bool),1)
K5=W["conv5_w"].astype(float).reshape(128,-1)
K5*= (W["bn5_gamma"]/np.sqrt(W["bn5_var"]+1e-5))[:,None]
F3=F.reshape(128,128,7)
G0=F@F.T
C5=corr(K5@K5.T)
from scipy.special import ndtr
g5=W["bn5_gamma"].astype(float); t5=W["bn5_beta"]/g5
phi=np.exp(-t5*t5/2)/np.sqrt(2*np.pi)
mean5=g5*(phi+t5*ndtr(t5))
var5=g5*g5*((1+t5*t5)*ndtr(t5)+t5*phi)-mean5*mean5
Gdiag=np.einsum("ick,jck,c->ij",F3,F3,var5)
Gcomp=np.einsum("ick,cd,jdk->ij",F3,C5,F3)
for name,G in [("raw",G0),("BN5 diagonal weighting",Gdiag),("composed with layer5",Gcomp)]:
    R=corr(G)
    print(name,"alignment with outgoing",np.corrcoef(R[mask],CA[mask])[0,1],
          "fc2-weighted",np.corrcoef(R[mask],CAH[mask])[0,1])
    print("nearest-correlation quantiles",np.quantile(np.max(R-2*np.eye(128),axis=1),[0,.25,.5,.75,1]))
for mix in (.25,.5,.75):
    R=corr((1-mix)*corr(G0)+mix*corr(Gcomp))
    print("composition mixture",mix,"alignment",np.corrcoef(R[mask],CA[mask])[0,1])
print("BN6 normalized thresholds",np.quantile(W["bn6_beta"]/W["bn6_gamma"],[0,.25,.5,.75,1]))
print("fc2 column norm quantiles",np.quantile(np.linalg.norm(B,axis=0),[0,.25,.5,.75,1]))
np.savez("/work/weight_geometry.npz",H=H,Graw=corr(G0),Gcomposed=corr(Gcomp),Gdiagonal=corr(Gdiag))
