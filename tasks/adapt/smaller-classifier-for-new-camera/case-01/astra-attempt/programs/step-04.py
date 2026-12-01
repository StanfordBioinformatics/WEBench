# WHY: Recover centering constants from affine weight/bias relations and inspect low-frequency kernel redundancy; no network is evaluated.
import numpy as np
from scipy.optimize import lsq_linear
s=np.load("/work/source_weights.npz")
def full(l):
    w=s[f"conv{l}_w"]
    if l!=4: return w.copy()
    z=np.zeros((96,96,3,3))
    for g in range(4): z[g*24:(g+1)*24,g*24:(g+1)*24]=w[g*24:(g+1)*24]
    return z
def dc(l):
    w=full(l); n={1:64,2:32,3:16,4:8,5:8,6:8}[l]
    d=2 if l==3 else 1
    h=(np.arange(w.shape[2])-w.shape[2]//2)*d
    v=(np.arange(w.shape[3])-w.shape[3]//2)*d
    return np.einsum("oihw,h,w->oi",w,1-np.abs(h)/n,1-np.abs(v)/n)
m={}
a=dc(1)
m[0]=np.linalg.lstsq(a,-s["conv1_b"],rcond=None)[0]
print("conv1 bias-derived RGB centering (standardized)",m[0],"pixel units",(m[0]+2)/4)
for l in range(2,7):
    a=dc(l); b=s[f"conv{l}_b"]
    scalar=np.clip(-b@a.sum(1)/(a.sum(1)@a.sum(1)),.1,1.5)
    ridge=.2
    sol=lsq_linear(np.vstack([a,ridge*np.eye(a.shape[1])]),
                   np.r_[-b,ridge*np.full(a.shape[1],scalar)],bounds=(.02,2))
    m[l-1]=sol.x
    rn=np.linalg.norm(full(l-1).reshape(a.shape[1],-1),axis=1)
    print("layer",l-1,"centering quantiles",np.round(np.quantile(sol.x,[0,.1,.5,.9,1]),3),
          "mean",round(sol.x.mean(),3),
          "bias residual",round(np.linalg.norm(a@sol.x+b)/np.linalg.norm(b),4),
          "corr with incoming row norm",round(np.corrcoef(sol.x,rn)[0,1],3))
    print("norm/centering ratio quantiles",np.round(np.quantile(rn/sol.x,[.1,.5,.9]),3))
w=s["conv1_w"]
coords=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
dist=((coords[:,None]-coords[None,:])**2).sum(-1)
for scale in [.6,1.,1.6,2.5]:
    C=np.exp(-dist/(2*scale*scale))
    G=np.einsum("oip,pq,jiq->oj",w.reshape(32,3,15),C,w.reshape(32,3,15))
    norms=np.sqrt(G.diagonal())
    cor=G/np.outer(norms,norms); np.fill_diagonal(cor,-1)
    print("smooth kernel metric",scale,"best cosine quantiles",np.round(np.quantile(cor.max(1),[0,.25,.5,.75,1]),3))
print("fc1 row-sum/norm quantiles",np.round(np.quantile(s["fc1_w"].sum(1)/np.linalg.norm(s["fc1_w"],axis=1),[0,.1,.25,.5,.75,.9,1]),3))
print("fc1 column norms quantiles",np.round(np.quantile(np.linalg.norm(s["fc1_w"],axis=0),[0,.1,.5,.9,1]),3))
np.savez("/work/centering.npz",**{f"m{k}":v for k,v in m.items()})
