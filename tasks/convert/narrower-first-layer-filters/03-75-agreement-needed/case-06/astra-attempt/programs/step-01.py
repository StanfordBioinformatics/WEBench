# WHY: Inspect supplied weights only to characterize spatial structure and scale.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print(type(W))
print(list(W.keys()))
w = np.asarray(W["conv1_w"], dtype=np.float64)
b = np.asarray(W["conv1_b"], dtype=np.float64)
print("column squared norms:", np.sum(w*w, axis=(0,1,2)))
print("row squared norms:", np.sum(w*w, axis=(0,1,3)))
print("channel squared norms:", np.sum(w*w, axis=(0,2,3)))
print("bias:", b)
print("filter norms:", np.sqrt(np.sum(w*w,axis=(1,2,3))))
print("spatial DC norms:", np.linalg.norm(w.sum(axis=(2,3)),axis=1))
print("horizontal profiles, summed over RGB and height:\n", w.sum(axis=(1,2)))
print("singular values of horizontal profiles:",
      np.linalg.svd(w.reshape(-1,5), compute_uv=False))
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
