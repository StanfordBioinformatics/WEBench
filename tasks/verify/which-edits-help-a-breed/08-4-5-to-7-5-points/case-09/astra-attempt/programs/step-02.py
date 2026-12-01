# WHY: Analyze edit directions against fc1 weight geometry and globally inactive ReLU units.
import numpy as np
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
F=np.asarray(W["fc2_w"])
cs=[15,19,2,17,16,0,3,14,6,10]
dead=(A.max(axis=1)<=0)&(a<=0)
active=(A.min(axis=1)>=0)&(a>=0)
print("globally inactive indices",np.flatnonzero(dead))
print("globally active indices",np.flatnonzero(active))
print("fc1 singular values",np.round(np.linalg.svd(A,compute_uv=False),5))
print("unit / bias / row norm / mean / min / max / positive fraction / output col norm / edit col norm")
Dall=np.concatenate([np.asarray(W[f"edit{j}_dw"]) for j in range(10)],axis=0)
for k in range(128):
    print(k,*np.round([a[k],np.linalg.norm(A[k]),A[k].mean(),A[k].min(),A[k].max(),
                      np.mean(A[k]>0),np.linalg.norm(F[:,k]),np.linalg.norm(Dall[:,k])],5))
print("edit projection statistics, unmasked and on positive fc1 entries")
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[r]
        print(j,r,"norm",np.linalg.norm(d),"dot bias",d@a,"dot relu bias",d@np.maximum(a,0),
              "product A norm",np.linalg.norm(d@A),"product positive A norm",np.linalg.norm(d@np.maximum(A,0)),
              "dot fc1 row means",d@A.mean(axis=1))
