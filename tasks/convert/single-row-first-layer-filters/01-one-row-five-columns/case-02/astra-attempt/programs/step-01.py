# WHY: Inspect supplied weights, especially row-collapse energy and spatial/color structure; no network is run.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print(type(W))
print(list(W.keys()))
w = np.asarray(W["conv1_w"], dtype=np.float64)
b = np.asarray(W["conv1_b"], dtype=np.float64)
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
print("first layer shape", w.shape)
print("row norms:", np.sqrt((w*w).sum(axis=(0,1,3))))
print("bias range:", b.min(), b.max())
print("channels: norm, bias, sumrow_norm, midrow_norm, vertical_odd_norm, DC_RGB")
for i in range(32):
    print(i, np.round([np.linalg.norm(w[i]), b[i], np.linalg.norm(w[i].sum(axis=1)),
          np.linalg.norm(w[i,:,1,:]), np.linalg.norm((w[i,:,2,:]-w[i,:,0,:])/np.sqrt(2))],4),
          np.round(w[i].sum(axis=(1,2)),4))
print("row Gram:", np.einsum('ocuv,ocwv->uw',w,w))
print("next-layer per-input-channel norm:", np.round(np.linalg.norm(W["conv2_w"], axis=(0,2,3)) if False else np.sqrt((W["conv2_w"]**2).sum(axis=(0,2,3))),4))
