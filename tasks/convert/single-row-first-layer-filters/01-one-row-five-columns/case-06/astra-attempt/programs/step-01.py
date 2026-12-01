# WHY: Inspect first-layer row structure and folded biases to guide a weight-only conversion.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("Keys:", list(W.keys()))
w = np.asarray(W["conv1_w"], dtype=np.float64)
b = np.asarray(W["conv1_b"], dtype=np.float64)
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
print("conv1 bias:", np.round(b, 4))
print("row norms:", np.sqrt(np.sum(w*w, axis=(1,3))))
print("Per-filter: norm, row-sum norm, vertical-odd fraction, vertical-even-curvature fraction, DC RGB")
for o in range(32):
    n = np.linalg.norm(w[o])
    rowsum = w[o].sum(axis=1)
    odd = (w[o,:,2,:]-w[o,:,0,:])/np.sqrt(2)
    curve = (w[o,:,0,:]-2*w[o,:,1,:]+w[o,:,2,:])/np.sqrt(6)
    print(o, np.round([n, np.linalg.norm(rowsum),np.linalg.norm(odd)/n,np.linalg.norm(curve)/n],4),
          np.round(w[o].sum(axis=(1,2)),4))
print("Whole-layer row correlation:")
a = w.transpose(2,0,1,3).reshape(3,-1)
print(np.corrcoef(a))
print("conv2 per-input norms:", np.round(np.linalg.norm(np.asarray(W["conv2_w"]).transpose(1,0,2,3).reshape(32,-1),axis=1),3))
