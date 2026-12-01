# WHY: Inspect supplied weights and camera geometry; no network is evaluated.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k,v in W.items()})
print("Keys:", list(W.keys()))
C = np.asarray(W["cam_resp"])
print("Camera responses:\n", C)
for a in range(2):
    for b in range(2):
        print("site", (a,b), "singular values", np.linalg.svd(C[a,b],compute_uv=False))
K = np.asarray(W["conv1_w"]).reshape(96,12)
print("conv1 singular values:", np.linalg.svd(K,compute_uv=False))
for n in ["bn1_g","bn1_b","bn1_mean","bn1_var"]:
    t=np.asarray(W[n])
    print(n, "range", (t.min(),t.max()), "mean", t.mean(), "std", t.std())
mu=np.linalg.lstsq(K, W["bn1_mean"],rcond=None)[0]
print("Least-squares standardized patch mean [C,2,2]:\n",mu.reshape(3,2,2))
print("Mean-equation relative residual:",np.linalg.norm(K@mu-W["bn1_mean"])/np.linalg.norm(W["bn1_mean"]))
