# WHY: Inspect supplied camera parameters and weight-only statistics; no network is evaluated.
import numpy as np
from pathlib import Path
print("Available arrays:", list(W.keys()))
for k in ("cam_mix", "cam_gain", "cam_gamma"):
    print(k, np.asarray(W[k]))
for k in ("conv1_w", "conv1_b", "conv2_w", "conv2_b", "conv3_b", "conv4_b", "conv5_b", "conv6_b", "fc1_b", "fc2_b"):
    a = np.asarray(W[k])
    print(k, a.shape, "min/max", a.min(), a.max(), "norm", np.linalg.norm(a))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/supplied.npz", **{k: np.array(v) for k, v in W.items()})
