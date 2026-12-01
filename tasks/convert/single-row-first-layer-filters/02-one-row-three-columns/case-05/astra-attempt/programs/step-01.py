# WHY: Inspect supplied weights to guide an analytic kernel reduction; no network is run.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("Keys:", list(W.keys()))
w=np.asarray(W["conv1_w"],dtype=np.float64)
b=np.asarray(W["conv1_b"],dtype=np.float64)
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
print("conv1 bias:",np.round(b,4))
print("conv1 norms:",np.round(np.linalg.norm(w.reshape(32,-1),axis=1),4))
print("Spatial RMS:\n",np.round(np.sqrt(np.mean(w*w,axis=(0,1))),4))
print("Spatial signed mean:\n",np.round(w.mean(axis=(0,1)),4))
for o in range(32):
    lum=w[o].sum(axis=0)
    col=w[o].sum(axis=(1,2))
    print("\nFilter",o,"bias",round(b[o],3),"RGB DC",np.round(col,3))
    print(np.round(lum,3))
print("\nLayer summaries:")
for k in W:
    v=np.asarray(W[k])
    print(k, v.shape, "rms",round(np.sqrt(np.mean(v*v)),5),"range",np.round([v.min(),v.max()],4))
