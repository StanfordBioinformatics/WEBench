# WHY: Estimate row-location statistics from weight distributions and compare their cross-layer alignment.
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import ndtr
a=np.asarray(W["fc1_w"]); v=np.asarray(W["fc2_w"])
r=a.mean(1); n=v.std(0)
summaries={"mean":r,"median":np.median(a,axis=1)}
for q in [.05,.1,.2,.3,.4]:
    summaries[f"midq{q}"]=(np.quantile(a,q,axis=1)+np.quantile(a,1-q,axis=1))/2
bound=1/np.sqrt(128)
sig=np.sqrt(np.maximum(a.var(1)-bound**2/3,.01**2))
loc=[]
for row,sd in zip(a,sig):
    def obj(m):
        p=ndtr((row-m+bound)/sd)-ndtr((row-m-bound)/sd)
        return -np.log(np.maximum(p,1e-100)).sum()
    loc.append(minimize_scalar(obj,bounds=(-.06,.06),method="bounded").x)
summaries["uniform_gaussian_location"]=np.array(loc)
base=np.column_stack([np.ones(128),n,n*n,v.mean(0),np.linalg.norm(a-r[:,None],axis=1)])
Q=np.linalg.qr(base)[0]
def resid(z): return z-Q@(Q.T@z)
vc=v-v.mean(1,keepdims=True)
groups=[[0,1,5,11],[2,3,7,8],[4,6,9,10]]
for name,z in summaries.items():
    rz=resid(z)
    xx=np.column_stack([base,(v-v.mean(0)).T[:,:11]])
    cf=np.r_[np.linalg.lstsq(xx,z,rcond=None)[0][-11:],0]
    cf-=cf.mean()
    print("\n",name,"std",round(z.std(),6),"class coefficients",np.round(cf,4))
    print("A choice, correlation with B8/C10 shift")
    for t in [-1,0,1,5,11]:
        cand=[t,8,10]
        d=sum((4*vc[j]-vc[g].sum(0) for j,g in zip(cand,groups) if j!=-1),np.zeros(128))
        print(t,round(np.corrcoef(rz,resid(d))[0,1],4),end="; ")
    print()
print("\nTrunk final-convolution weight and bias summaries")
cw=np.asarray(W["conv6_w"]).reshape(128,-1); cb=np.asarray(W["conv6_b"])
print("conv6 norm quantiles",np.quantile(np.linalg.norm(cw,axis=1),[0,.1,.5,.9,1]))
print("conv6 bias quantiles",np.quantile(cb,[0,.1,.5,.9,1]))
np.savez("/work/row_summaries.npz",**summaries)
