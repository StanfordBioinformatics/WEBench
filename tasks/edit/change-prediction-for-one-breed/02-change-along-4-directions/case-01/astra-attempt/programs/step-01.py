# WHY: Inspect available arrays and weight-only head geometry; export supplied inputs for EXECUTE.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q","request","close_breeds","unrelated_breeds"]:
    a=np.asarray(W[name])
    print(name,a.shape,"range",float(a.min()),float(a.max()),"norm",float(np.linalg.norm(a)))
    if a.size<=32: print(a)
np.savez("/work/weights.npz",**{k:np.asarray(W[k]) for k in W.keys()})
imgs=np.concatenate([W["target_images"],W["close_images"],W["unrelated_images"]])
for start in range(0,len(imgs),12):
    np.save(f"/work/examples_{start}.npy",imgs[start:start+12])
np.save("/work/examples.npy",imgs)
F=np.asarray(W["fc2_w"])
print("fc2 row norms",np.linalg.norm(F,axis=1))
print("fc2 column norms quantiles",np.quantile(np.linalg.norm(F,axis=0),[0,.1,.5,.9,1]))
print("fc1 singular values",np.linalg.svd(W["fc1_w"],compute_uv=False)[::8])
