# WHY: Inspect supplied weight tensors and output-edit structure using weights only.
import numpy as np
print(type(W))
print(list(W.keys()))
F=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
print("fc2 norms", np.linalg.norm(F,axis=1))
print("fc2 bias", b)
cs=[15,19,2,17,16,0,3,14,6,10]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    rownorm=np.linalg.norm(D,axis=1)
    s=np.linalg.svd(D,compute_uv=False)
    print(j,"breed",c,"norm",np.linalg.norm(D),"row norms",np.round(rownorm,5))
    print(" singular values",np.round(s[:8],6),"target min/max",D[c].min(),D[c].max(),
          "target sum",D[c].sum(),"alignment",np.dot(D[c],F[c]))
