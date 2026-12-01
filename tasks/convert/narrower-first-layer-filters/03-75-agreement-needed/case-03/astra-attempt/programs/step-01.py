# WHY: Inspect supplied weight tensors and spatial filter statistics; no network is run.
import numpy as np
from pathlib import Path
print("keys:", list(W.keys()))
w=np.asarray(W["conv1_w"], dtype=np.float64)
b=np.asarray(W["conv1_b"], dtype=np.float64)
print("shape:",w.shape)
print("bias:",np.round(b,4))
print("filter norms:",np.round(np.linalg.norm(w.reshape(32,-1),axis=1),4))
print("column energy:",np.sum(w*w,axis=(0,1,2)))
print("row energy:",np.sum(w*w,axis=(0,1,3)))
print("channel energy:",np.sum(w*w,axis=(0,2,3)))
print("spatial summed filters (RGB sum):")
for i in range(32):
    print(i, np.round(w[i].sum(axis=0),3).tolist())
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
