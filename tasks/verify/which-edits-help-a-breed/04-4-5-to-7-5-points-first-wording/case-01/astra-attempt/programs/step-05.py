# WHY: Complete sparse-component inspection and compare signs across source-weight
# ranges; no inputs or network activations are computed.
import numpy as np
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"])
targets=[8,17,3,15,19,14,18,1,16,2]
for j in [6,7,8,9]:
    c=targets[j]; D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"TARGET",c)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
        v=D[r]; ix=np.where(abs(v)>.004)[0]
        print("ROW",r,": index edit fc2_target fc1_sum")
        for k in ix[np.argsort(B[c,ix])[::-1]]:
            print("%3d % 10.6f % 9.5f % 9.5f"%(k,v[k],B[c,k],A[k].sum()))
print("\nAll edits: per-target-weight-range component norms, sums, signs")
for j,c in enumerate(targets):
    v=np.asarray(W[f"edit{j}_dw"])[c]
    print("EDIT",j)
    for low,high in [(-1,0),(0,.04),(.04,.08),(.08,1)]:
        mask=(B[c]>=low)&(B[c]<high)
        vv=v[mask]
        print((low,high), "n",len(vv),"norm",np.linalg.norm(vv),"sum",vv.sum(),
              "pos/neg >.004",np.sum(vv>.004),np.sum(vv<-.004))
