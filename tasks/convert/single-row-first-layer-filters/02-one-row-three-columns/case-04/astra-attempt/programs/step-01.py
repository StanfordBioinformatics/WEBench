# WHY: Inspect supplied weights to guide a weight-only kernel conversion.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
print("Names:", list(W.keys()))
w = np.asarray(W["conv1_w"], dtype=np.float64)
b = np.asarray(W["conv1_b"], dtype=np.float64)
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
print("conv1 spatial RMS:\n", np.sqrt(np.mean(w*w, axis=(0,1))))
print("Bias:", np.round(b, 4))
print("Per filter: norm, DC norm, row-sum norm, center-row norm, conv2 input norm")
v = np.asarray(W["conv2_w"])
for o in range(32):
    print(o, *np.round([np.linalg.norm(w[o]),
                        np.linalg.norm(w[o].sum(axis=(1,2))),
                        np.linalg.norm(w[o].sum(axis=1)),
                        np.linalg.norm(w[o,:,1,:]),
                        np.linalg.norm(v[:,o,:,:])], 5))
print("Luminance filters (channel sum):")
for o in range(32):
    print(o, np.round(w[o].sum(axis=0), 3))
print("Other weight/bias scales:")
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()),float(a.max())),
          "RMS", float(np.sqrt(np.mean(a*a))))
