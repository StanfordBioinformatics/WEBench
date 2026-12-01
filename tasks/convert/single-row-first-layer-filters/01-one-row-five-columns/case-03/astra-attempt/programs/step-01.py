# WHY: Inspect only supplied weights to understand which spatial and colour components the conversion must preserve.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("Keys:", list(W.keys()))
w = np.asarray(W["conv1_w"], dtype=np.float64)
b = np.asarray(W["conv1_b"], dtype=np.float64)
print("conv1 biases:", np.round(b, 5))
print("Total norm:", np.linalg.norm(w))
print("Row norms:", np.sqrt(np.sum(w*w, axis=(0,1,3))))
print("Row cosine matrix:")
rows = np.moveaxis(w,2,0).reshape(3,-1)
print(np.round(rows @ rows.T / np.outer(np.linalg.norm(rows,axis=1), np.linalg.norm(rows,axis=1)),4))
s = w.sum(axis=2)
print("channel | norm | row-sum norm | DC RGB | bias")
for k in range(32):
    print(k, round(np.linalg.norm(w[k]),4), round(np.linalg.norm(s[k]),4),
          np.round(w[k].sum(axis=(1,2)),3), round(b[k],4))
for k in (0,1,2,3,4,5,6,7):
    print("Filter",k,":",np.round(w[k],3))
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
