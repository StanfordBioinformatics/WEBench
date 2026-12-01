# WHY: Inspect edit structure and weight statistics without running any network.
import numpy as np
print("Keys:", list(W.keys()))
F=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
print("fc2 range/norm:", F.min(), F.max(), np.linalg.norm(F))
print("fc2 bias:", b)
targets=[3,9,19,8,13,14,17,12,15,1]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    s=np.linalg.svd(D,compute_uv=False)
    r=np.linalg.norm(D,axis=1)
    M=D[c]-np.delete(D,c,axis=0)
    print("\nedit",j,"target",c,"norm",np.linalg.norm(D),"range",D.min(),D.max())
    print("row norms",np.round(r,5))
    print("singular values",np.round(s[:8],6))
    print("target row sum",D[c].sum(),"margin min/max",M.min(),M.max(),
          "margin nonnegative",np.all(M>=0),"nonpositive",np.all(M<=0))
