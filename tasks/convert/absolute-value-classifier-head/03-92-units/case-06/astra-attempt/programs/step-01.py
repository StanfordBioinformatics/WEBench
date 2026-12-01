# WHY: Inspect supplied weight tensors and domain bounds without evaluating the network.
import numpy as np
from pathlib import Path
print("Available:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", float(a.min()), float(a.max()))
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
B = np.column_stack([W["src_W"], W["src_b"]])
rn = np.linalg.norm(B, axis=1)
an = np.linalg.norm(W["src_A"], axis=0)
U = B/rn[:,None]
cos = U @ U.T
np.fill_diagonal(cos, -np.inf)
nearest = cos.max(axis=1)
print("Augmented row norms:", np.quantile(rn,[0,.1,.5,.9,1]))
print("Output-column norm * row norm:",np.quantile(an*rn,[0,.1,.25,.5,.75,.9,1]))
print("Nearest positive cosine:", np.quantile(nearest,[0,.1,.25,.5,.75,.9,1]))
print("Pairs cosine > .99:", [(int(i),int(j),round(float(cos[i,j]),7)) for i in range(128) for j in range(i+1,128) if cos[i,j]>.99])
lo,hi=W["box_lo"],W["box_hi"]
L=np.maximum(W["src_W"],0)@lo+np.minimum(W["src_W"],0)@hi+W["src_b"]
H=np.maximum(W["src_W"],0)@hi+np.minimum(W["src_W"],0)@lo+W["src_b"]
print("Always active:", np.flatnonzero(L>=0).tolist())
print("Always inactive:", np.flatnonzero(H<=0).tolist())
print("Bounds ranges:", (L.min(),L.max()),(H.min(),H.max()))
