# WHY: Compare edit coefficients with head-weight structure, without evaluating activations.
import numpy as np
F, A, q = W["fc2_w"], W["fc1_w"], W["fc1_b"]
cs = [14,11,2,13,1,3,17,16,12,19]
D = np.stack([W[f"edit{j}_dw"][c] for j,c in enumerate(cs)])
print("feature: fc1_bias rownorm rowsum min max fc2_colnorm edits[0:10]")
for k in range(128):
    print(k, *np.round([q[k],np.linalg.norm(A[k]),A[k].sum(),A[k].min(),A[k].max(),np.linalg.norm(F[:,k])],4),
          np.round(D[:,k],4))
print("edits weight-only summary")
for j,c in enumerate(cs):
    E = W[f"edit{j}_dw"]
    for r in np.flatnonzero(np.linalg.norm(E,axis=1)>0):
        v = E[r]
        cor = F @ v / np.linalg.norm(F,axis=1) / np.linalg.norm(v)
        print(j,"row",r,"sum",v.sum(),"possum",np.maximum(v,0).sum(),
              "fc2_cos",np.round(cor,3),
              "fc1_backnorm",np.linalg.norm(v@A))
