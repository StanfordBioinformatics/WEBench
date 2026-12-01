# WHY: Inspect weight-only edit structure and alignments; no network is evaluated.
import numpy as np
print(type(W))
print(list(W.keys()))
F=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
print("fc2 row norms:",np.linalg.norm(F,axis=1))
print("fc2 biases:",b)
cs=[8,17,3,15,19,14,18,1,16,2]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    m=D[c]-np.delete(D,c,axis=0)
    s=np.linalg.svd(D,compute_uv=False)
    print("\nedit",j,"breed",c,"norm",np.linalg.norm(D),"row norms",np.round(np.linalg.norm(D,axis=1),4))
    print("D min/max/mean",D.min(),D.max(),D.mean(),"singular values",np.round(s[:8],5))
    print("target margin increments min/max, fractions >=0/<=0",m.min(),m.max(),np.mean(m>=0),np.mean(m<=0))
    print("target row sum/norm/align F",D[c].sum(),np.linalg.norm(D[c]),D[c]@F[c],
          "total align F",np.sum(D*F))
