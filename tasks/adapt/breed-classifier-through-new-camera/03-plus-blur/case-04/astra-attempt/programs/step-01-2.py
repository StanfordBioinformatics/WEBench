# WHY: Inspect camera parameters and weight statistics without running the network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("arrays:", list(W.keys()))
for k in ("cam_mix", "cam_gain", "cam_gamma", "cam_blur"):
    print(k, np.asarray(W[k]))
for k in ("conv1_w", "conv1_b", "conv2_w", "conv2_b", "attn_q"):
    a = np.asarray(W[k])
    print(k, "shape", a.shape, "range", (a.min(), a.max()),
          "mean", a.mean(), "std", a.std())
np.savez("/work/original.npz", **{k: np.asarray(v) for k, v in W.items()})
