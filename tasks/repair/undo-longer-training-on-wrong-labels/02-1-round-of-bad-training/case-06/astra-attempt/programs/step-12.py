# WHY: Construct and compare analytic weight-only repairs using adjacent-head Gram alignment, not network behavior.
import numpy as np
from scipy.optimize import minimize
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; B=D["fc2_w"]; n=128; M=D["mislabel_matrix"]
P=np.eye(n)-np.ones((n,n))/n
u,s,vh=np.linalg.svd(A@P,full_matrices=False)
wi=1/(1+2*np.maximum(s*s-.7,0))
w=u@(wi*(u.T@np.ones(n)));w/=w.sum()
dr=B@w;ref=dr[[4,5,9,11]].mean()
src=[[0,3,6],[7,8,10]];rec=[1,2]
ms=np.array([dr[g].mean()-ref for g in src])
mr=dr[rec]-ref
ms=.5*ms+.5*ms.mean()
mr=.5*mr+.5*mr.mean()
d=np.zeros(12)
for g,t,ss,rr in zip(src,rec,ms,mr):
    d[g]=ss;d[t]=rr
V=[]
for g,t in zip(src,rec):
    v=np.zeros(12);v[g]=-1/3;v[t]=1;v/=np.linalg.norm(v);V.append(v)
V=np.stack(V)
vtotal=V.sum(0)/np.sqrt(2)
q=vtotal@B;qd=vtotal@d
qe=q-.75*qd
B0=B-d[:,None]
Bc=B0-B0.mean(0,keepdims=True)
G=Bc.T@(M.T-np.eye(12))@Bc
A0=A-.19*np.outer(qe,np.ones(n))-.05*G@A@P
target=A0@A0.T
mask=~np.eye(n,dtype=bool)
X=np.column_stack([np.ones(mask.sum()),target[mask]])
Pi=np.linalg.pinv(X)
def diag(C):
    C=C-C.mean(0,keepdims=True)
    gram=C.T@C
    co=Pi@gram[mask]
    res=gram[mask]-X@co
    return np.mean(res**2),np.corrcoef(gram[mask],target[mask])[0,1],co
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print("proposed output offsets to remove",d)
print("fault contrast offsets",V@d,"total",qd)
print("A0 mean/std and edit norm",A0.mean(),A0.std(),np.linalg.norm(A0-A))
Braw=B.copy()
for v in V: Braw-=np.outer(v,np.full(n,(v@B).mean()))
for name,C in [("source",B),("raw-contrast-only",Braw),("residual-roles",B0)]:
    print("head Gram",name,diag(C))
for t in [0,.5,.75,1,1.25]:
    C=Braw+t*(B0-Braw)
    print("group-offset fraction",t,diag(C))
# Contrast scaling restores only part of the within-group norm difference.
scales=[]
for v,g in zip(V,src):
    S=B0[g]-B0[g].mean(0)
    sd=np.sqrt(np.sum(S*S)/2/128)
    scales.append(np.clip(np.sqrt(sd/np.std(v@B0)),1,1.15))
for scale_strength in [0,.5,1,1.5]:
    C=B0.copy()
    for v,scale in zip(V,scales):
        C+=np.outer(v,scale_strength*(scale-1)*(v@B0))
    print("contrast-strength",scale_strength,"scales",scales,"diag",diag(C))
np.savez("/work/proposed_design.npz",A0=A0,B0=B0,d=d,V=V,qe=qe,G=G,scales=np.array(scales),w=w)
