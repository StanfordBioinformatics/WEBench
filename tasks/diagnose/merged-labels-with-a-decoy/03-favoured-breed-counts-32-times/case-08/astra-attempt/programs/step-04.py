# WHY: Separate output-row offsets from fc1 structural directions using weight-only projections.
import numpy as np
f = np.asarray(W["fc1_w"])
v = np.asarray(W["fc2_w"])
fc = f-f.mean(axis=1,keepdims=True)
u,s,vt = np.linalg.svd(fc,full_matrices=False)
print("fc1 row-centered singular values:",np.round(s[:20],4))
for k in [0,3,5,8,10,12,16,20,32,48,64]:
    X=np.column_stack([np.ones(128),u[:,:k]])
    coef=np.linalg.lstsq(X,v.T,rcond=None)[0]
    print("K",k,"offsets",np.round(coef[0],5))
print("Distributions by fc1 row-norm quartile: row, mean, 90th percentile")
norm=np.linalg.norm(f,axis=1)
for q in range(4):
    ix=np.argsort(norm)[32*q:32*(q+1)]
    print("quartile",q)
    print(np.round(np.column_stack([v[:,ix].mean(1), np.quantile(v[:,ix],.9,axis=1)]),5))
print("Distributions by fc1 row-sum quartile")
for q in range(4):
    ix=np.argsort(f.sum(1))[32*q:32*(q+1)]
    print("quartile",q)
    print(np.round(np.column_stack([v[:,ix].mean(1), np.quantile(v[:,ix],.9,axis=1)]),5))
