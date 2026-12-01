# WHY: Inspect supplied weight tensors and spatial/filter statistics without evaluating the network.
import numpy as np
print("keys:", list(W.keys()))
w = np.asarray(W["conv1_w"])
b = np.asarray(W["conv1_b"])
print("conv1 shape", w.shape)
print("bias:", np.round(b, 5))
print("weight range", w.min(), w.max())
print("spatial RMS:\n", np.round(np.sqrt(np.mean(w*w, axis=(0,1))), 5))
print("channel/filter norms", np.round(np.linalg.norm(w.reshape(32,-1), axis=1), 4))
print("outer-column squared-energy fraction", np.sum(w[:,:,:,[0,4]]**2)/np.sum(w*w))
print("RGB-summed filters:")
for i in range(32):
    print(i, "bias", round(float(b[i]),4), "RGB norms",
          np.round(np.sqrt(np.sum(w[i]**2,axis=(1,2))),3))
    print(np.round(w[i].sum(axis=0),3))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W.keys()})
