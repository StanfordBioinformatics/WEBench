# WHY: Inspect supplied weights and camera operators to assess recoverable colour information.
import numpy as np
from pathlib import Path
np.set_printoptions(precision=6, suppress=True, linewidth=140)
Path("/work").mkdir(exist_ok=True)
print("Keys:", list(W.keys()))
R = np.asarray(W["cam_resp"])
print("Camera responses:\n", R)
for a in range(2):
    for b in range(2):
        print("site", (a,b), "singular values", np.linalg.svd(R[a,b], compute_uv=False))
F = np.asarray(W["conv1_w"]).reshape(96,12)
print("conv1 singular values:", np.linalg.svd(F, compute_uv=False))
for name in ["bn1_g","bn1_b","bn1_mean","bn1_var"]:
    v = np.asarray(W[name])
    print(name, "min/max/mean/std:", v.min(), v.max(), v.mean(), v.std())
print("bn1_var:", W["bn1_var"])
np.savez("/work/source_weights.npz", **{k:np.array(v, dtype=np.float64) for k,v in W.items()})
