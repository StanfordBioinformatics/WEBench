# WHY: Inspect weight-only statistics to identify the stated row-constant damage.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("Arrays:", list(W.keys()))
for name in ["fc1_w", "fc1_b", "fc2_w", "fc2_b", "attn_q"]:
    a = np.asarray(W[name], dtype=np.float64)
    print(name, a.shape, "range", (a.min(),a.max()), "mean",a.mean(),"sd",a.std(),
          "norm",np.linalg.norm(a))
for name in ["fc1_w","fc2_w"]:
    a = np.asarray(W[name],dtype=np.float64)
    rm = a.mean(1)
    centered = a-rm[:,None]
    print("\n",name)
    print("row means:",np.array2string(rm, precision=5, max_line_width=140))
    print("row centered norms:",np.array2string(np.linalg.norm(centered,axis=1), precision=4,max_line_width=140))
    print("singular values raw:",np.linalg.svd(a,compute_uv=False)[:24])
    print("singular values row-centered:",np.linalg.svd(centered,compute_uv=False)[:24])
print("fc2 biases:",W["fc2_b"])
print("mislabel_matrix:\n",W["mislabel_matrix"])
np.savez("/work/original_head.npz",**{k:np.asarray(W[k]) for k in ["fc1_w","fc1_b","fc2_w","fc2_b"]})
