# WHY: Analyze head-feature weight geometry, sign constraints, and edit concentration; no inputs or activations are evaluated.
import numpy as np
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
F=np.asarray(W["fc2_w"])
cs=[15,19,2,17,16,0,3,14,6,10]
print("fc1 singular values:",np.linalg.svd(A,compute_uv=False))
print("fc1 bias range",a.min(),a.max(),"row positive counts",np.sum(A>0,axis=1))
dead=np.flatnonzero((A.max(axis=1)<=0)&(a<=0))
print("provably dead for nonnegative g:",dead)
print("fc1 row sums",np.round(A.sum(axis=1),4))
print("fc1 biases",np.round(a,4))
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[r]
        inds=np.argsort(abs(d))[-10:][::-1]
        print("\nedit",j,"row",r,"top features",inds)
        print("delta",np.round(d[inds],5))
        print("fc1 bias",np.round(a[inds],4),"fc1 row sum",np.round(A.sum(axis=1)[inds],4))
        print("d*A norm",np.linalg.norm(d@A),"d*b",d@a,
              "norm(d+)",np.linalg.norm(np.maximum(d,0)),"norm(d-)",np.linalg.norm(np.minimum(d,0)))
        print("cos fc2 rows",np.round(F@d/(np.linalg.norm(F,axis=1)*np.linalg.norm(d)),4))
