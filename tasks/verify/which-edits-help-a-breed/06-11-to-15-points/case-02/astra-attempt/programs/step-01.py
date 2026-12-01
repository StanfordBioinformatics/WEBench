# WHY: Inspect supplied weight arrays and edit structure using weight-only statistics.
import numpy as np
print("keys", list(W.keys()))
F=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("fc2 row norms", np.linalg.norm(F,axis=1))
print("fc2 bias",b)
cs=[3,8,14,10,12,6,11,5,9,2]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    dc=D[c]-np.mean(np.delete(D,c,axis=0),axis=0)
    fc=F[c]-np.mean(np.delete(F,c,axis=0),axis=0)
    print("\nEDIT",j,"CLASS",c,"norm",np.linalg.norm(D))
    print("row norms",np.linalg.norm(D,axis=1))
    print("row means",D.mean(axis=1))
    print("singular values",np.linalg.svd(D,compute_uv=False)[:8])
    print("target relative min/max/mean",dc.min(),dc.max(),dc.mean(),
          "positive",np.sum(dc>0),"cos target",dc@fc/(np.linalg.norm(dc)*np.linalg.norm(fc)))
