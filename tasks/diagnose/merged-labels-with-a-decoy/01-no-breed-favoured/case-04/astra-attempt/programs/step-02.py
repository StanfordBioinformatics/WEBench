# WHY: Compare fc2 weight distributions across structural subsets of fc1 units, without evaluating activations.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
V=np.asarray(W["fc2_w"]); F=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
s=F.sum(1); n=np.linalg.norm(F,axis=1)
print("fc2 quantiles at 0,.1,.25,.5,.75,.9,1")
print(np.quantile(V,[0,.1,.25,.5,.75,.9,1],axis=1).T)
print("fc2 means for fc1 row-sum quartiles")
q=np.argsort(s)
print(np.array([V[:,p].mean(1) for p in np.array_split(q,4)]).T)
print("fc2 stds for same quartiles")
print(np.array([V[:,p].std(1) for p in np.array_split(q,4)]).T)
print("fc2 correlations with fc1 row sum, row norm, bias")
print(np.corrcoef(np.vstack([V,s,n,a]))[:12,12:])
print("fc1 row sum and row norm correlation",np.corrcoef(s,n))
print("fc1 columns: mean, std, norm quantiles")
for v in [F.mean(0),F.std(0),np.linalg.norm(F,axis=0)]:
    print(np.quantile(v,[0,.1,.25,.5,.75,.9,1]))
print("fc2 group-centered row means / norms")
for group in [[0,1,4,7],[2,3,8,10],[5,6,9,11]]:
    v=V[group]
    print(group,"means",v.mean(1),"centered norms",np.linalg.norm(v-v.mean(0),axis=1))
print("fc2 top 16 weights per row, mean bottom 16, mean middle 64")
for i in range(12):
    v=np.sort(V[i])
    print(i, v[-16:].mean(),v[:16].mean(),v[32:96].mean())
