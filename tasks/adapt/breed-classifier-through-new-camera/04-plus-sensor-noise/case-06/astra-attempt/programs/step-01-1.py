# WHY: Inspect supplied camera parameters and weight statistics to design a weight-only camera compensation.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("keys:", list(W.keys()))
for k in ("cam_mix", "cam_gain", "cam_gamma", "cam_blur", "cam_noise"):
    print(k, np.asarray(W[k]))
for k in ("conv1_w", "conv1_b", "conv2_w", "conv2_b"):
    a=np.asarray(W[k])
    print(k, "shape", a.shape, "min,max", a.min(), a.max(),
          "norm", np.linalg.norm(a), "mean,std", a.mean(), a.std())
print("conv1 spatial norms", np.sqrt(np.sum(np.asarray(W["conv1_w"])**2,axis=(0,1))))
np.savez("/work/original.npz", **{k:np.asarray(v) for k,v in W.items()})
