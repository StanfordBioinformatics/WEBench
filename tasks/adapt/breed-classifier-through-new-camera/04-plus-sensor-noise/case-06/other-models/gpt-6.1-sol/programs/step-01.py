# WHY: Inspect supplied camera parameters and weight statistics to design an analytic camera compensation.
import numpy as np, os
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in ["cam_mix","cam_gain","cam_gamma","cam_blur","cam_noise"]:
    print(k, np.asarray(W[k]))
for k in ["conv1_w","conv1_b","conv2_w","conv2_b","attn_q"]:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", a.min(), a.max(), "mean/std", a.mean(), a.std())
np.savez("/work/source_arrays.npz", **{k:np.asarray(W[k]) for k in W.keys()})
print("work files:", os.listdir("/work"))
