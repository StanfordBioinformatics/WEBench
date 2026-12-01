# WHY: Analyze cross-layer weight geometry and output tails to distinguish shared drift from class-specific directions.
import numpy as np
from scipy.stats import pearsonr
D=np.load("/work/head_original.npz"); A=D["A"]; B=D["B"]; F=A[:,:128]; Q=B[:,:128]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("output row quantiles")
print(np.quantile(Q,[0,.05,.25,.5,.75,.95,1],axis=1).T)
print("fc1 rowmean quantiles",np.quantile(F.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 colmean quantiles",np.quantile(F.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("fc1 bias-rowmean corr",np.corrcoef(A[:,-1],F.mean(1))[0,1])
print("fc1 rownorm quantiles", np.quantile(np.linalg.norm(F,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("guaranteed inactive rows",np.flatnonzero((F<=0).all(1)&(A[:,-1]<=0)))
stats=np.array([F.mean(1), np.linalg.norm(F,axis=1), A[:,-1], Q.mean(0), Q.std(0)])
print("corr meanA,normA,biasA,meanB,stdB\n",np.corrcoef(stats))
groups={"unaffected":[0,3,6,7],"dog_donors":[1,2,11],"cat_donors":[4,8,10],"targets":[5,9]}
for k,ids in groups.items():
    m=Q[ids].mean(0)
    print(k,"corr with fc1 rowmean/norm/bias:",np.corrcoef(np.r_[m[None,:],stats[:3]])[0,1:])
print("head centered inner products B*F:\n", (Q-Q.mean(0))@(F-F.mean(0)))
print("neurons sorted by fc1 rowmean; [id, meanA, normA, biasA, meanB, stdB]")
idx=np.argsort(F.mean(1))
print(np.c_[np.arange(128), stats.T][idx][::4])
print("B per quartile of fc1 rowmean:")
for idx in np.array_split(idx,4):
    print("count",len(idx),"Ameanrange",F.mean(1)[idx][[0,-1]],"B row means",Q[:,idx].mean(1))
print("fc1 columnnorm vs conv6 rownorm corr", np.corrcoef(np.linalg.norm(F,axis=0),np.linalg.norm(W["conv6_w"].reshape(128,-1),axis=1))[0,1])
