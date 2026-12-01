# WHY: Inspect supplied weight tensors and first-layer structure without running the network.
import numpy as np
print("Available tensors:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, "min/max", float(a.min()), float(a.max()), "norm", float(np.linalg.norm(a)))
a = np.asarray(W["conv1_w"])
b = np.asarray(W["conv1_b"])
print("conv1 bias:", b)
print("Column energy:", np.sum(a*a, axis=(0,1,2)))
print("Per-filter [norm, bias, DC_R, DC_G, DC_B, horizontal moment norm, vertical moment norm]:")
dx = np.arange(-2,3)[None,None,None,:]
dy = np.arange(-1,2)[None,None,:,None]
for i in range(32):
    dc = a[i].sum(axis=(1,2))
    mx = (a[i:i+1]*dx).sum(axis=(0,2,3))
    my = (a[i:i+1]*dy).sum(axis=(0,2,3))
    print(i, np.round(np.r_[np.linalg.norm(a[i]),b[i],dc,np.linalg.norm(mx),np.linalg.norm(my)],5))
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
