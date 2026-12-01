# WHY: Inspect head weights directly for row-wise shifts and structural differences; no network is run.
import numpy as np
print("Arrays:", [(k, np.asarray(v).shape) for k,v in W.items()])
V=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("class bias mean std L1 L2 positive_fraction min q10 median q90 max")
for j in range(12):
    v=V[j]
    print(j, b[j], v.mean(),v.std(),np.abs(v).sum(),np.linalg.norm(v),(v>0).mean(), *np.quantile(v,[0,.1,.5,.9,1]))
print("fc1 bias quantiles",np.quantile(W["fc1_b"],[0,.1,.25,.5,.75,.9,1]))
print("fc1 row-norm quantiles",np.quantile(np.linalg.norm(W["fc1_w"],axis=1),[0,.1,.25,.5,.75,.9,1]))
np.savez("/work/weights.npz", **W)
