# WHY: Analyze head weights and edit coordinates; detect units provably inactive for nonnegative g.
import numpy as np
A = np.asarray(W["fc1_w"]); b = np.asarray(W["fc1_b"])
F = np.asarray(W["fc2_w"])
Ds = np.stack([W[f"edit{j}_dw"] for j in range(10)])
dead = (A.max(axis=1)<=0)&(b<=0)
print("fc1 singular values:",np.round(np.linalg.svd(A,compute_uv=False),4))
print("provably inactive:",np.flatnonzero(dead))
print("index, fc1 min/max/mean/norm/bias, fc2 colnorm, combined edit norm")
dn=np.linalg.norm(Ds,axis=(0,1))
for k in np.argsort(-dn):
    print(k, *np.round([A[k].min(),A[k].max(),A[k].mean(),np.linalg.norm(A[k]),b[k],
                       np.linalg.norm(F[:,k]),dn[k]],5))
for j,c in enumerate([17,13,2,7,18,4,0,12,14,8]):
    D=Ds[j]
    print("\nedit",j)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        inds=np.argsort(-np.abs(D[r]))[:16]
        print("row",r,"largest coordinates",list(zip(inds.tolist(),np.round(D[r,inds],5).tolist())))
        print("fc1 bias dot:",D[r]@b,"fc1 row-norm dot:",D[r]@np.linalg.norm(A,axis=1),
              "positive fc2 own-row dot:",D[r]@np.maximum(F[c],0))
