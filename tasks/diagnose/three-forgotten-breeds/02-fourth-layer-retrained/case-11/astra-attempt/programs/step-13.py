# WHY: Derive reference directions by least squares between unchanged weight tensors, then test conv4 alignments.
import numpy as np
from scipy.optimize import nnls
from itertools import combinations
z=np.load("/work/weights.npz")
G=np.repeat(np.eye(4),24,axis=0); b=z["conv4_b"]
def collapse(a):
    kh,kw=a.shape[-2:]
    wy=1-np.abs(np.arange(kh)-(kh-1)/2)/8
    wx=1-np.abs(np.arange(kw)-(kw-1)/2)/8
    return np.einsum("oihw,h,w->oi",a,wy,wx)
A5=collapse(z["conv5_w"]); A6=collapse(z["conv6_w"])
C=collapse(z["conv4_w"]); A4=np.zeros((96,96))
for g in range(4): A4[24*g:24*(g+1),24*g:24*(g+1)]=C[24*g:24*(g+1)]
F2=z["fc2_w"]; F1=z["fc1_w"]; Fc=F2-F2.mean(0)
q=np.maximum(F2,0)@F1
d=np.maximum(np.maximum(q,0)@A6,0)@A5
d-=d.mean(0)
mu0=-np.cov(A5.sum(1),z["conv5_b"])[0,1]/np.var(A5.sum(1),ddof=1)
beta=(z["conv5_b"]+mu0*A5.sum(1)).mean()
print("centering-reference base",mu0,"bias intercept",beta)
u,s,v=np.linalg.svd(A5,full_matrices=False)
print("A5 singular values",np.round(np.quantile(s,[0,.1,.5,.9,1]),4))
B=np.column_stack([G,b])
proj=lambda x:x-B@np.linalg.lstsq(B,x,rcond=None)[0]
V=proj(d.T); V/=np.linalg.norm(V,axis=0)
scores=[]
for lam in [.01,.03,.1,.3,1,3,10,100]:
    shift=np.linalg.solve(A5.T@A5+lam*np.eye(96),A5.T@(beta-z["conv5_b"]-A5.sum(1)*mu0))
    ref=mu0+shift
    r=proj(A4@ref)
    ridge=np.linalg.solve(V.T@V+.25*np.eye(16),V.T@r)
    fits=[]
    for ix in combinations(range(16),3):
        co,err=nnls(-V[:,ix],r);fits.append((err,ix,np.round(co,2)))
    fits.sort(key=lambda t:t[0])
    print("\nlambda",lam,"reference min/mean/max/sd",np.round([ref.min(),ref.mean(),ref.max(),ref.std()],3),
          "weight-bias reconstruction residual",round(np.linalg.norm(A5@ref+z["conv5_b"]-beta),3))
    print("ridge",np.round(ridge,2))
    print("top",[(round(t[0],3),t[1],t[2].tolist()) for t in fits[:3]])
    scores.append(ridge)
np.save("/work/centering_scores.npy",np.array(scores))
