# WHY: Inspect supplied weights and edit structure using weight-only statistics.
import numpy as np
print(type(W))
print(list(W.keys()))
F=np.asarray(W['fc2_w']); b=np.asarray(W['fc2_b'])
cs=[15,19,2,17,16,0,3,14,6,10]
print("fc2 norms",np.linalg.norm(F,axis=1))
print("fc2 bias",b)
for j,c in enumerate(cs):
    D=np.asarray(W[f'edit{j}_dw'])
    s=np.linalg.svd(D,compute_uv=False)
    rownorm=np.linalg.norm(D,axis=1)
    rel=D[c]-D
    print("\nEDIT",j,"class",c,"norm",np.linalg.norm(D),"sv",s[:6])
    print("rownorm",np.round(rownorm,4))
    print("target min/max/mean",D[c].min(),D[c].max(),D[c].mean(),
          "target frac positive",np.mean(D[c]>0))
    print("relative min/max",rel.min(),rel.max(),
          "relative positive fraction",np.mean(rel[np.arange(20)!=c]>0))
