# WHY: Measure weight-only alignment, spatial structure, and upstream metrics relevant to channel merging.
import numpy as np
from scipy.linalg import svdvals
S=np.load("/work/source_weights.npz")
v=S["conv6_w"].astype(float)[:,:,:,0]
scale=S["bn6_gamma"]/np.sqrt(S["bn6_var"]+1e-5)
v*=scale[:,None,None]
f=S["fc1_w"].astype(float)
q=S["fc2_w"].astype(float)
for l in [4,5,6]:
    for key in ["gamma","beta","mean","var"]:
        a=S[f"bn{l}_{key}"]
        print(f"bn{l}_{key}", "quantiles",np.quantile(a,[0,.1,.25,.5,.75,.9,1]))
print("fc2 singular",svdvals(q))
print("fc1 column sum quantiles",np.quantile(f.sum(0),[0,.25,.5,.75,1]))
def rep(name,x):
    sv=svdvals(x)
    print(name,"energy",[(r,round(float(np.sum(sv[:r]**2)/np.sum(sv**2)),5)) for r in [8,12,16,20,24,32,48]])
rep("F @ V",f@v.reshape(128,-1))
rep("F @ spatial sum V",f@v.sum(2))
rep("V spatial sum",v.sum(2))
print("spatial DC fraction",np.linalg.norm(v.sum(2))**2/(7*np.linalg.norm(v)**2))
print("spatial cosine",np.corrcoef(v.transpose(2,0,1).reshape(7,-1)))
r=f.T@f
r/=np.sqrt(np.diag(r)[:,None]*np.diag(r)[None,:])
c=v.reshape(128,-1)@v.reshape(128,-1).T
c/=np.sqrt(np.diag(c)[:,None]*np.diag(c)[None,:])
print("incoming-outgoing cos correlation",np.corrcoef(c[np.triu_indices(128,1)],r[np.triu_indices(128,1)]))
for l in [5,6]:
    t=S[f"conv{l}_w"].astype(float)
    t*= (S[f"bn{l}_gamma"]/np.sqrt(S[f"bn{l}_var"]+1e-5))[:,None,None,None]
    rep(f"layer {l} filters",t.reshape(128,-1))
p=S["conv5_w"].astype(float).reshape(128,-1)
p*= (S["bn5_gamma"]/np.sqrt(S["bn5_var"]+1e-5))[:,None]
cov=p@p.T
d=np.sqrt(np.diag(cov))
cov/=d[:,None]*d[None,:]
eig,U=np.linalg.eigh(cov)
print("conv5 correlation eig top",eig[-24:][::-1])
vv=np.einsum("ick,cj->ijk",v,U*np.sqrt(np.maximum(eig,0)))
rep("V conv5 metric",vv.reshape(128,-1))
rep("F V conv5 metric",f@vv.reshape(128,-1))
cc=vv.reshape(128,-1)@vv.reshape(128,-1).T
cc/=np.sqrt(np.diag(cc)[:,None]*np.diag(cc)[None,:])
np.fill_diagonal(cc,-np.inf)
print("upstream closest cosine",np.quantile(cc.max(1),[0,.1,.25,.5,.75,.9,1]))
print("bn6 beta",S["bn6_beta"])
print("bn6 gamma",S["bn6_gamma"])
