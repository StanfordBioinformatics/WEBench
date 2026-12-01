# WHY: Inspect only supplied weight tensors to assess row structure and scales.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
w = np.asarray(W["conv1_w"])
b = np.asarray(W["conv1_b"])
print("dtype, shape:", w.dtype, w.shape)
print("row norms:", np.sqrt(np.sum(w*w, axis=(0,1,3))))
s = w.sum(axis=2)
print("channel: norm, row-sum norm, bias, rowwise norms")
for i in range(32):
    print(i, np.round([np.linalg.norm(w[i]), np.linalg.norm(s[i]), b[i]],5),
          np.round(np.sqrt(np.sum(w[i]**2,axis=(0,2))),5))
print("row inner products:")
r=w.transpose(2,0,1,3).reshape(3,-1)
print(r@r.T)
print("conv1 biases:", b)
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
