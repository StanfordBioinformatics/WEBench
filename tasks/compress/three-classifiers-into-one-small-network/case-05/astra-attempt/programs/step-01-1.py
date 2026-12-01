# WHY: Inspect the supplied weight tensors and save a local copy for weight-only calculations.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print(type(W))
keys = list(W.keys())
print("arrays:", len(keys))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in keys})
for j in range(3):
    print("MEMBER", j)
    for name in ["conv1_w","conv1_b","conv2_w","conv2_b","conv3_w","conv3_b",
                 "conv4_w","conv4_b","conv5_w","conv5_b","conv6_w","conv6_b",
                 "attn_q","fc1_w","fc1_b","fc2_w","fc2_b"]:
        v = np.asarray(W[f"m{j}_{name}"])
        print(name, v.shape, "min/max", np.round([v.min(), v.max()],4),
              "mean/std", np.round([v.mean(),v.std()],5))
