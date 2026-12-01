# WHY: Inspect supplied weight tensors and first-layer spatial statistics without running the network.
import numpy as np
from pathlib import Path

print("W type:", type(W))
print("names:", list(W.keys()))
w = np.asarray(W["conv1_w"], dtype=np.float64)
b = np.asarray(W["conv1_b"], dtype=np.float64)
print("first-layer shape:", w.shape)
print("column squared norms:", np.sum(w*w, axis=(0,1,2)))
print("row squared norms:", np.sum(w*w, axis=(0,1,3)))
print("bias:", np.round(b, 5))
print("filter norms:", np.round(np.linalg.norm(w.reshape(32,-1),axis=1),5))
print("DC gains per colour:\n", np.round(w.sum(axis=(2,3)),4))
print("filters, summed over colour:\n", np.round(w.sum(axis=1),4))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
