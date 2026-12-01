# WHY: Inspect the supplied weights to guide an analytic kernel-support conversion.
import numpy as np
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "norm", float(np.linalg.norm(a)), "range", (float(a.min()), float(a.max())))
w = np.asarray(W["conv1_w"])
b = np.asarray(W["conv1_b"])
print("conv1 bias:", b)
print("Energy by horizontal position:", np.sum(w*w, axis=(0,1,2)))
print("Energy by input channel:", np.sum(w*w, axis=(0,2,3)))
print("Per-output norms:", np.sqrt(np.sum(w*w, axis=(1,2,3))))
for o in range(8):
    print("FILTER", o, "bias", b[o])
    print(np.round(w[o], 4))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
