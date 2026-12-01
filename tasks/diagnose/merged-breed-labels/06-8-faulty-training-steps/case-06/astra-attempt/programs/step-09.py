# WHY: Check that the diagnosis survives smooth spectral weighting and report class-specific weight associations.
import numpy as np, itertools
a=np.asarray(W["fc1_w"]); v=np.asarray(W["fc2_w"])
cw=np.asarray(W["conv6_w"]).reshape(128,-1)
u,s,_=np.linalg.svd(cw,full_matrices=False)
groups=[[0,1,5,11],[2,3,7,8],[4,6,9,10]]
vc=v-v.mean(1,keepdims=True)
ds={j:4*vc[j]-vc[g].sum(0) for g in groups for j in g}
r=a.mean(1); n=v.std(0)
base=np.column_stack([np.ones(128),n,n*n,v.mean(0),np.linalg.norm(a-r[:,None],axis=1)])
Q=np.linalg.qr(base)[0]
def resid(z): return z-Q@(Q.T@z)
cand=[x for x in itertools.product(*[[-1]+g for g in groups]) if x!=(-1,-1,-1)]
D=np.array([sum((ds[t] for t in x if t!=-1),np.zeros(128)) for x in cand])
DR=resid(D.T).T
print("conv6 singular value quantiles",np.round(np.quantile(s,[0,.25,.5,.75,.9,.95,1]),4))
for lam in [0,.01,.03,.1,.3,1,3,10]:
    direction=u@((u.T@np.ones(128))/(s*s+lam))
    direction/=direction.sum()
    z=a@direction
    rz=resid(z)
    corr=(DR@rz)/(np.linalg.norm(DR,axis=1)*np.linalg.norm(rz))
    ids=np.argsort(corr)[-4:][::-1]
    print("ridge",lam,"effective coordinates",round(1/(direction@direction),1),
          [(cand[j],round(float(corr[j]),4)) for j in ids])
for k in [0,4,8,16]:
    direction=np.ones(128)-u[:,:k]@(u[:,:k].T@np.ones(128))
    z=a@direction/direction.sum()
    x=np.column_stack([base,(v-v.mean(0)).T[:,:11]])
    cf=np.r_[np.linalg.lstsq(x,z,rcond=None)[0][-11:],0]
    cf-=cf.mean()
    print("Projected PCs",k,"class coefficients",np.round(cf,4))
