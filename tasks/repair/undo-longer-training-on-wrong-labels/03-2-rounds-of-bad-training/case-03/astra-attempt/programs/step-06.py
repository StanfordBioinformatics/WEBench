# WHY: Estimate uncertainty and partial pooling for output-weight offsets using only weight quantiles.
import numpy as np
z=np.load("/work/head_original.npz"); A,b,C,d=[z[k] for k in ("A","b","C","d")]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
lost=np.array([0,4,5,8,9,11]); keep=np.array([1,2,6,7]); targets=np.array([3,10])
ps=np.linspace(.50,.95,10)
q=np.quantile(C,ps,axis=1).T
ref=q[keep].mean(0)
X=np.column_stack([ref,np.ones(len(ref))])
fits={}
for name,rows in [("lost",lost),("targets",targets)]:
    a,o=np.linalg.lstsq(X,q[rows].mean(0),rcond=None)[0]
    rowoffset=(q[rows]-a*ref).mean(1)
    # Healthy row offsets are estimated from unaffected rows, not from network behavior.
    healthy_offset=(q[keep]-ref).mean(1)
    natural_var=np.var(healthy_offset,ddof=1)
    observed_var=np.var(rowoffset,ddof=1)
    pooling=max(0.,1-a*a*natural_var/observed_var) if observed_var>0 else 0.
    print(name,"slope, pooled offset",a,o)
    print("row offsets",rowoffset)
    print("reference natural offset SD",np.sqrt(natural_var),"observed offset SD",np.sqrt(observed_var),"EB pooling fraction",pooling)
    print("offsets with 50% pooling",o+0.5*(rowoffset-o))
    fits[name]=(a,o,rowoffset)
# Bias diagnostic for the selected smooth contrast direction.
Cc=C-C.mean(1,keepdims=True)
L=np.zeros((2,12)); L[0,[0,3,5,8]]=-1; L[0,3]=3
L[1,[4,9,10,11]]=-1; L[1,10]=3
r=A.mean(1); Ar=A-r[:,None]
ctrl=np.column_stack([np.ones(128),np.linalg.norm(Ar,axis=1),Cc.mean(0),Cc.std(0)])
ctrl[:,1:]=(ctrl[:,1:]-ctrl[:,1:].mean(0))/ctrl[:,1:].std(0)
f=np.tanh((L@Cc).sum(0)/.5); f-=f.mean()
Xh=np.column_stack([ctrl,f])
cr=np.linalg.lstsq(Xh,r,rcond=None)[0]
cb=np.linalg.lstsq(Xh,b,rcond=None)[0]
print("Incoming mean coefficient:",cr[-1],"incoming bias coefficient:",cb[-1],"ratio:",cb[-1]/cr[-1])
u=cr[-1]*f
print("Proposed incoming shift range, SD",u.min(),u.max(),u.std())
print("Weight-product diagnostic C*u by breed:",C@u)
print("Proposed bias shift range",(cb[-1]*f).min(),(cb[-1]*f).max())
