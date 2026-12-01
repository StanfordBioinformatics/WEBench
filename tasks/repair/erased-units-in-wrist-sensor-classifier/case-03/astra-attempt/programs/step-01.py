# WHY: Inspect weight statistics and spectra without evaluating the network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("keys", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"min/max",a.min(),a.max(),"mean/std",a.mean(),a.std())
    if a.ndim==2:
        s=np.linalg.svd(a,compute_uv=False)
        print("singular values",np.round(s[:24],4))
lost=np.asarray(W["lost_units"],int)
good=np.setdiff1d(np.arange(16),lost)
print("lost",lost,"good",good)
print("b1",np.quantile(W["b1"],[0,.1,.25,.5,.75,.9,1]))
print("b2",W["b2"])
print("W2 row norms",np.linalg.norm(W["W2"],axis=1))
print("W3 col norms",np.linalg.norm(W["W3"],axis=0))
print("W1 row norms",np.quantile(np.linalg.norm(W["W1"],axis=1),[0,.1,.25,.5,.75,.9,1]))
np.savez("/work/weights.npz", **{k:np.asarray(W[k]) for k in W})
