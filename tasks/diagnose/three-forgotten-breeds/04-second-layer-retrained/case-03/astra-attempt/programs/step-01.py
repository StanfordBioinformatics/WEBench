# WHY: Inspect the supplied weight tensors and save a local copy for weight-only analysis.
import numpy as np
from pathlib import Path
print(type(W))
names = ["conv1_w","conv1_b","conv2_w","conv2_b","conv3_w","conv3_b","conv4_w","conv4_b",
         "conv5_w","conv5_b","conv6_w","conv6_b","attn_q","fc1_w","fc1_b","fc2_w","fc2_b"]
a = {k: np.asarray(W[k]) for k in names}
np.savez("/work/weights.npz", **a)
for k,v in a.items():
    print(k, v.shape, "mean",round(float(v.mean()),5), "sd",round(float(v.std()),5),
          "range",np.round([v.min(),v.max()],4))
print("head biases",np.round(a["fc2_b"],4))
print("fc2 row norms",np.round(np.linalg.norm(a["fc2_w"],axis=1),4))
