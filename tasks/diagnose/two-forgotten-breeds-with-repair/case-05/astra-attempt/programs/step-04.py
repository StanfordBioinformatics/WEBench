# WHY: Use generalized eigendecomposition and weight-only whitening to inspect class-specific loss of alignment.
import numpy as np
from scipy.linalg import eigh
z=np.load("/work/original.npz"); c=np.load("/work/contractions.npz"); g=np.load("/work/grams.npz")
E=c["E"].sum(axis=2); G5=g["G5"]; G6=g["G6"]
Q=np.linalg.qr(np.vstack([np.eye(11),-np.ones((1,11))]))[0]
def summarize(label,A,B):
    aa=Q.T@A@Q; bb=Q.T@B@Q
    val,vec=eigh(aa,bb)
    cv=Q@vec
    cv=cv/np.max(abs(cv),axis=0)
    print(label,"eigenvalues",np.round(val,4))
    print("weakest 4 class coefficient vectors:\n",np.round(cv[:,:4].T,3))
    p=np.linalg.pinv(B,rcond=1e-7)
    ratio=np.diag(p@A@p)/np.maximum(np.diag(p@B@p),1e-12)
    print("dual ratios",np.round(ratio,4))
summarize("raw",E@G5@E.T,E@G6@E.T)
d=np.sqrt(np.diag(G5)/np.diag(G6))
Gn=G5/np.outer(d,d)
summarize("row-scaled",E@Gn@E.T,E@G6@E.T)
summarize("conv5 to directional norm",E@G5@E.T,E@E.T)
# Direct upstream/downstream class correlations with shared components removed.
for ridge in [0,0.01,0.1,1.0]:
    dual=np.linalg.solve(E@E.T + (ridge+1e-8)*np.eye(12),E)
    print("ridge",ridge,"G5 energy",np.round(np.einsum("ji,ik,jk->j",dual,G5,dual),5))
# Channel residuals after adjacent-Gram least squares (strictly weights).
ix=np.triu_indices(128,1)
X=np.stack([G6[ix],np.ones(len(ix[0]))],axis=1)
coef=np.linalg.lstsq(X,G5[ix],rcond=None)[0]
R=G5-coef[0]*G6-coef[1]
rval,rvec=np.linalg.eigh(R)
print("Gram fit",coef,"residual extreme eigenvalues",np.round(np.r_[rval[:10],rval[-10:]],3))
for k in range(5):
    v=rvec[:,k]
    align=E@v/np.linalg.norm(E,axis=1)
    print("residual low mode",k,"class cosines",np.round(align,3))
