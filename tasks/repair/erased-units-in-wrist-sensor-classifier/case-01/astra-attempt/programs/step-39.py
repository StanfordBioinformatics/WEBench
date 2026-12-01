# WHY: Measure local weight-Gram balance correlations to decide whether a balance-based refinement is justified.
import numpy as np
from scipy.spatial.distance import cdist
I=np.load("/work/initialization.npz")
A=W["W1"];B=W["W2"]
K=np.setdiff1d(np.arange(16),W["lost_units"].astype(int))
aa=np.c_[A,W["b1"]];a0=np.c_[I["W1"],I["b1"]]
target=B[K].T@B[K]-I["W2"][K].T@I["W2"][K]
grams={"normdiff":aa@aa.T-a0@a0.T,
       "dAdA":(aa-a0)@(aa-a0).T,
       "cross":(aa-a0)@a0.T+a0@(aa-a0).T}
idx=np.triu_indices(320,1)
z=np.c_[W["b1"],A[:,:48].sum(1),A[:,48:].sum(1),
        np.linalg.norm(A[:,:48],axis=1),np.linalg.norm(A[:,48:],axis=1)]
z=(z-z.mean(0))/z.std(0)
dist=cdist(z,z,"sqeuclidean")[idx]
for frac in [.01,.03,.1,.3,1]:
    sel=dist<=np.quantile(dist,frac)
    print("nearest weight-geometry fraction",frac,"pairs",sel.sum(),
          [(name,float(np.corrcoef(g[idx][sel],target[idx][sel])[0,1])) for name,g in grams.items()])
print("diagonal balance correlations",
      [(name,float(np.corrcoef(np.diag(g),np.diag(target))[0,1])) for name,g in grams.items()])
