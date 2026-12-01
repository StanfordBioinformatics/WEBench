# WHY: Inspect supplied weights and spatial structure; no network is run.
import numpy as np
print(type(W))
print(list(W.keys()))
w = np.asarray(W["conv1_w"])
b = np.asarray(W["conv1_b"])
print("conv1 shape", w.shape)
print("bias", np.round(b, 4))
print("filter norms", np.round(np.linalg.norm(w.reshape(32,-1),axis=1), 4))
print("column squared norms", np.sum(w*w, axis=(0,1,2)))
print("column mean", np.mean(w, axis=(0,1,2)))
print("horizontal inner products\n", np.einsum("ocuv,ocuz->vz", w, w))
print("row squared norms", np.sum(w*w,axis=(0,1,3)))
print("RGB Gram\n", np.einsum("ocuv,oduv->cd",w,w))
for o in range(32):
    print("filter",o,"bias",round(float(b[o]),4))
    print(np.round(w[o],3))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
