# WHY: Inspect supplied weight statistics and breed-head geometry; no network is run.
import numpy as np
from pathlib import Path

print(type(W))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, "range", (float(a.min()), float(a.max())),
          "mean", float(a.mean()), "std", float(a.std()))
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
groups = [[1,5], [0,2,3,4], [10,11,12,13,14,16,17,19], [6,7,8,9,15,18]]
Ac = A-A.mean(axis=0)
G = Ac @ Ac.T
norms = np.sqrt(np.diag(G))
cos = G / norms[:,None] / norms[None,:]
print("fc2 biases:", np.round(b,4))
print("centered row norms:", np.round(norms,4))
print("centered cosine matrix:\n",np.round(cos,2))
print("singular values:",np.round(np.linalg.svd(Ac,compute_uv=False),4))
for i,g in enumerate(groups):
    v=Ac[g].mean(axis=0)
    print("group",i,"mean norm",np.linalg.norm(v),"mean bias",b[g].mean(),
          "within cosine",cos[np.ix_(g,g)].mean())
Path("/work").mkdir(exist_ok=True)
