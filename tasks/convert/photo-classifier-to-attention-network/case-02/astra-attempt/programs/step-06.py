# WHY: Derive centering vectors and boundary-averaged channel operators solely from weights.
import numpy as np
from scipy.linalg import qr
S=np.load("/work/source_weights.npz")
D={}
spec={2:(32,32,2,1),3:(16,16,1,2),4:(8,8,1,1),5:(8,8,1,1),6:(8,8,1,1)}
for i,(H,WW,stride,dilation) in spec.items():
    w=S[f"conv{i}_w"]; kh,kw=w.shape[2:]
    rates=np.empty((kh,kw))
    for a in range(kh):
        ys=np.arange(0,H,stride)+(a-kh//2)*dilation
        for b in range(kw):
            xs=np.arange(0,WW,stride)+(b-kw//2)*dilation
            rates[a,b]=np.mean((ys>=0)&(ys<H))*np.mean((xs>=0)&(xs<WW))
    A=np.einsum("oihw,hw->oi",w,rates)
    if i==4:
        B=np.zeros((96,96))
        for g in range(4):
            B[24*g:24*(g+1),24*g:24*(g+1)]=A[24*g:24*(g+1)]
        A=B
    b=S[f"conv{i}_b"]
    s=A.sum(1)
    c=-s@b/(s@s)
    lam=.3
    mu=c+np.linalg.solve(A.T@A+lam*np.eye(A.shape[1]),-A.T@(b+c*s))
    D[f"A{i}"]=A
    D[f"mu{i-1}"]=mu
    D[f"beta{i}"]=b+A@mu
    print(i,"mean coefficient",c,"channel coefficient range",
          np.round(np.quantile(mu,[0,.1,.5,.9,1]),3),
          "bias remainder norm",np.linalg.norm(D[f"beta{i}"]))
# A final centering scale inherited from the preceding rectified layer.
D["mu6"]=np.full(128,float(np.mean(D["mu5"])))
np.savez("/work/algebra.npz",**D)
# Inspect effective late filter geometry after the prescribed residual-layer condensation.
K=.7*D["A5"]@(np.eye(96)+D["A4"])
u,s,v=np.linalg.svd(K,full_matrices=False)
print("effective conv5 ranks",
      [np.searchsorted(np.cumsum(s*s)/(s@s),t)+1 for t in [.5,.9,.99]])
F=K/np.maximum(np.linalg.norm(K,axis=1,keepdims=True),1e-12)
C=F@F.T; np.fill_diagonal(C,0)
print("effective conv5 absolute partner cosine",
      np.round(np.quantile(abs(C).max(1),[0,.25,.5,.75,1]),3))
