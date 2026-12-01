# WHY: Inspect supplied weight tensors and first-layer structure without evaluating the network.
import numpy as np
from pathlib import Path

print(type(W))
print(list(W.keys()))
w=np.asarray(W["conv1_w"])
b=np.asarray(W["conv1_b"])
print("conv1",w.shape,w.dtype,"range",w.min(),w.max())
print("bias",b)
r=w.sum(axis=2)
print("row-sum norm / full norm",np.linalg.norm(r)/np.linalg.norm(w))
print("per filter: norm, row-sum norm, center norm, DC, bias")
for k in range(32):
    print(k,*(round(float(a),5) for a in (
        np.linalg.norm(w[k]),np.linalg.norm(r[k]),np.linalg.norm(w[k,:,1]),
        w[k].sum(),b[k])))
np.savez("/work/source_weights.npz",**{k:np.asarray(v) for k,v in W.items()})
