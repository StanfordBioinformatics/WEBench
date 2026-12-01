# WHY: Inspect supplied weights and spatial structure; no network evaluation is performed.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
w = np.asarray(W["conv1_w"], dtype=np.float64)
b = np.asarray(W["conv1_b"], dtype=np.float64)
print("conv1 shape:", w.shape)
print("column squared norms:", np.sum(w*w,axis=(0,1,2)))
print("row squared norms:", np.sum(w*w,axis=(0,1,3)))
print("bias:", np.round(b,4))
print("channel covariance of weights:\n", np.einsum("ocuv,oduv->cd",w,w))
print("Per-filter: norm, outer-energy-fraction, bias, RGB DC")
for o in range(32):
    print(o, np.round(np.linalg.norm(w[o]),4),
          np.round(np.sum(w[o,:,:,[0,4]]**2)/np.sum(w[o]**2),4),
          np.round(b[o],4), np.round(w[o].sum(axis=(1,2)),4))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
