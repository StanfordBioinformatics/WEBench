# WHY: Measure head geometry, hidden-unit activity proxies, and trunk weight scales without evaluating any inputs.
import numpy as np
from scipy.stats import pearsonr
d=np.load("/work/head.npz"); A,b,B,c=[d[k] for k in ["A","b","B","c"]]
np.set_printoptions(precision=4,suppress=True,linewidth=200)
groups={"unaffected":[0,3,6,7],"removed_dog":[1,2,11],"removed_cat":[4,8,10],"recipients":[5,9]}
stats=np.stack([A.mean(1),np.linalg.norm(A,axis=1),b,B.mean(0),B.std(0)]+[B[v].mean(0) for v in groups.values()],axis=1)
print("Columns: fc1 mean, fc1 norm, fc1 bias, fc2 mean, fc2 std, unaffected, removed_dog, removed_cat, recipients")
print("correlations:\n",np.corrcoef(stats.T))
print("per-unit table (units sorted by fc1 row mean):")
for i in np.argsort(A.mean(1)):
    print(i,stats[i],B[:,i])
print("fc1 column means:",A.mean(0))
print("fc1 bias vs row mean:",pearsonr(b,A.mean(1)))
for name in ["conv5_w","conv5_b","conv6_w","conv6_b"]:
    x=np.asarray(W[name])
    print(name,"mean/std/range",x.mean(),x.std(),x.min(),x.max())
print("conv6 bias:",W["conv6_b"])
print("conv6 output filter norms:",np.linalg.norm(W["conv6_w"].reshape(128,-1),axis=1))
print("fc2 row quantiles:\n",np.quantile(B,[0,.1,.25,.5,.75,.9,1],axis=1).T)
