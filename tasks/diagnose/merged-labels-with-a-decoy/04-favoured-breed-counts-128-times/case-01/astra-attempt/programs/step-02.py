# WHY: Compare output-weight statistics across hidden-unit weight structure; no network inputs or activations are computed.
import numpy as np
d=np.load("/work/head.npz")
F,b,A,a=(d[k] for k in ("F","b","A","a"))
np.set_printoptions(precision=4,suppress=True,linewidth=180)
s=A.mean(axis=1)
r=np.linalg.norm(A,axis=1)
print("fc1 row norm quantiles", np.quantile(r,[0,.1,.25,.5,.75,.9,1]))
print("fc2 column std quantiles",np.quantile(F.std(axis=0),[0,.1,.25,.5,.75,.9,1]))
print("fc2 row correlations\n",np.corrcoef(F))
print("fc2 row means across quartiles sorted by fc1 row mean")
ix=np.argsort(s)
print(np.stack([F[:,p].mean(axis=1) for p in np.array_split(ix,4)],axis=1))
print("fc2 row means across quartiles sorted by fc1 row norm")
ix=np.argsort(r)
print(np.stack([F[:,p].mean(axis=1) for p in np.array_split(ix,4)],axis=1))
print("fc2 row means across quartiles sorted by fc2 column std")
ix=np.argsort(F.std(axis=0))
print(np.stack([F[:,p].mean(axis=1) for p in np.array_split(ix,4)],axis=1))
print("fc2 means for top fc1 row means")
for n in [16,32,48,64,80,96,112,128]:
    print(n, np.round(F[:,np.argsort(s)[-n:]].mean(axis=1),4))
print("fc1 row summary and corresponding fc2 column (highest 32 row means)")
for i in np.argsort(s)[-32:][::-1]:
    print(i, "fc1",np.round([s[i],r[i],a[i]],4),"fc2",F[:,i])
print("F@A row stats: means, norms")
P=F@A
print(np.c_[P.mean(axis=1),np.linalg.norm(P,axis=1)])
