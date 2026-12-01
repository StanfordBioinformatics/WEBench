# WHY: Inspect coordinatewise edit structure and its relation to head weights; no activations are computed.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=220)
C=[8,17,3,15,19,14,18,1,16,2]
A=W["fc1_w"]; F=W["fc2_w"]
V=np.stack([W[f"edit{j}_dw"][c] for j,c in enumerate(C)])
Vn=V/np.linalg.norm(V,axis=1)[:,None]
print("Target edit magnitude quantiles:")
for j,v in enumerate(V):
    print(j,np.quantile(np.abs(v),[0,.1,.25,.5,.75,.9,.95,1]))
print("Columns: index, fc1 row sum, fc1 positive sum, fc2 row mean, normalized target-edit coefficients")
for k in range(128):
    print(k,round(A[k].sum(),4),round(np.maximum(A[k],0).sum(),4),
          round(F[:,k].mean(),4),np.round(Vn[:,k],5))
print("\nTarget edit projections onto target fc2 positive/negative parts:")
for j,c in enumerate(C):
    v=V[j]
    print(j,"positive",v@np.maximum(F[c],0),
          "negative",v@np.minimum(F[c],0),"fc1 row sums",v@A.sum(axis=1),
          "fc1 bias",v@W["fc1_b"])
