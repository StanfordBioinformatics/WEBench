# WHY: Inspect supplied camera parameters and weight statistics to design an analytic camera correction.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_arrays.npz", **{k: np.array(v) for k, v in W.items()})
for k in ("cam_mix", "cam_gain", "cam_gamma", "cam_blur", "cam_noise"):
    print(k, np.asarray(W[k]))
for k in ("conv1_w", "conv1_b", "conv2_w", "conv2_b"):
    a = np.asarray(W[k])
    print(k, "shape", a.shape, "range", (a.min(), a.max()), "rms", np.sqrt(np.mean(a*a)))
w = np.asarray(W["conv1_w"])
print("conv1 spatial sums:", np.round(w.sum(axis=(2,3)), 4))
print("conv1 biases:", W["conv1_b"])
