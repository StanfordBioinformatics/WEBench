# WHY: Fit statistical relationships among weights only, distinguishing a shared corruption shift from existing specialization.
import numpy as np
from scipy.optimize import least_squares
D=np.load("/work/weights.npz"); A=D["fc1_w"]; B=D["fc2_w"]; b=D["fc1_b"]
m=A.mean(1); r=np.linalg.norm(A-m[:,None],axis=1)
cs=np.zeros((2,12)); cs[0,2]=3; cs[0,[3,8,10]]=-1
cs[1,4]=3; cs[1,[0,1,7]]=-1
ds=cs@B
dog=np.zeros(12); dog[[5,6,9,11]]=1/4; dog[[0,1,2,3,4,7,8,10]]=-1/8
catdog=dog@B
n=np.linalg.norm(B-B.mean(0),axis=0)
print("fc2 row quantiles (min, .1, .25, median, .75, .9, max)")
print(np.round(np.quantile(B,[0,.1,.25,.5,.75,.9,1],axis=1).T,4))
print("contrast means,std",ds.mean(1),ds.std(1),"correlation",np.corrcoef(ds))
for opts in ["norm","norm+catdog","norm+bias","norm+catdog+bias"]:
    base=[np.ones(128),r*r,n*n]
    if "catdog" in opts: base.append(catdog)
    if "bias" in opts: base.append(b)
    X=np.column_stack(base+[ds[0],ds[1]])
    co=np.linalg.lstsq(X,m,rcond=None)[0]
    res=m-X@co
    pred=ds.T@co[-2:]
    print(opts,"coef",co,"res std",res.std(),"shift mean/std/range",pred.mean(),pred.std(),[pred.min(),pred.max()])
    print("repaired mean quantiles",np.quantile(m-pred,[0,.1,.25,.5,.75,.9,1]))
# Bin by fc1 centered norm, to measure output-row shifts in neurons with different training histories.
print("fc2 rowmean in norm quartiles")
for low,high in zip([0,.25,.5,.75],[.25,.5,.75,1]):
    lo,hi=np.quantile(r,[low,high]); mask=(r>=lo)&(r<=hi)
    print(low,high,"n",mask.sum(),"fc1 m",m[mask].mean(), "B means",np.round(B[:,mask].mean(1),4))
print("fc2 mean conditioned on strongly negative/positive fc1 means")
for lo,hi in [(-1,-.02),(-.02,-.01),(-.01,0),(0,.01),(.01,1)]:
    mask=(m>=lo)&(m<hi)
    print(lo,hi,mask.sum(),np.round(B[:,mask].mean(1),4))
print("fc1 rownorm correlations with class contrasts",np.corrcoef(np.vstack([r,ds,catdog])))
