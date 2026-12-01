# WHY: Inspect supplied weights and spatial filter structure without evaluating the network.
import numpy as np
print(type(W))
print(list(W.keys()))
w=np.asarray(W["conv1_w"])
b=np.asarray(W["conv1_b"])
print("conv1 dtype/shape",w.dtype,w.shape)
print("bias",np.round(b,5))
print("filter norms",np.round(np.linalg.norm(w.reshape(32,-1),axis=1),5))
print("row energy",np.round(np.sum(w*w,axis=(0,1,3)),5))
print("column energy",np.round(np.sum(w*w,axis=(0,1,2)),5))
print("channel sums per filter\n",np.round(w.sum(axis=(2,3)),4))
for o in range(32):
    print("FILTER",o,"bias",round(float(b[o]),4))
    print("RGB sum:\n",np.round(w[o].sum(axis=0),4))
print("other weight norms")
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, float(np.linalg.norm(a)), float(a.min()),float(a.max()))
np.savez("/work/original_weights.npz",**{k:np.asarray(W[k]) for k in W})
