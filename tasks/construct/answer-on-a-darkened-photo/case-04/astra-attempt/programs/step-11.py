# WHY: Inspect weight-derived scale consistency and prepare joint source/shortened-filter comparisons.
import numpy as np
from pathlib import Path
exec(Path("/work/build_designs.py").read_text())
g=dict(np.load("/work/geometry.npz"))
for l in [1,2,3,5,6]:
    ratio=np.sqrt(np.maximum(np.diag(g[f"G{l}"]),1e-12))/g[f"m{l}"]
    print("layer",l,"Gram row scale / bias-decomposition coefficient",
          np.round(np.quantile(ratio,[0,.1,.25,.5,.75,.9,1]),3))
# Parameter-only comparison of the first shortened filter bank.
raw=project(Z["conv1_w"],ell=2)
rgb=np.full((3,3),.85)+np.eye(3)*.15
Gt=gram(raw,rgb,ell=2)
raw*=np.clip(np.sqrt(np.diag(g["G1"])/np.maximum(np.diag(Gt),1e-12)),.65,2)[:,None,None,None]
Gs=g["G1"]; Gt=gram(raw,rgb,ell=2)
p=positions(3,5); q=positions(3,3)
X=np.einsum("oik,ij,kl,pjl->op",Z["conv1_w"].reshape(32,3,-1),
            rgb,spatial(p,q,2),raw.reshape(32,3,-1),optimize=True)
co=np.diag(X)/np.sqrt(np.diag(Gs)*np.diag(Gt))
print("Original/shortened same-row weight correlations",
      np.round(np.quantile(co,[0,.1,.25,.5,.75,.9,1]),3))
