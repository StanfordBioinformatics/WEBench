# WHY: Inspect supplied weights and singular spectra without running any network.
import numpy as np, os
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W:
    v=np.asarray(W[k])
    print(k, v.shape, v.dtype, "norm", np.linalg.norm(v), "min/max", (v.min(),v.max()))
    if v.ndim==2:
        s=np.linalg.svd(v,compute_uv=False)
        print("spectrum:", np.round(s[:30],6))
        print("energy at ranks 6,10,20:", [float(np.sum(s[:r]**2)/np.sum(s**2)) for r in [6,10,20]])
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
print("work files:", os.listdir("/work"))
