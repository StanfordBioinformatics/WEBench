# WHY: Inspect supplied camera parameters and weight-only statistics to design an analytic camera compensation.
import numpy as np
import os
print("W keys:", list(W.keys()))
for k in ["cam_mix","cam_gain","cam_gamma","cam_blur","cam_noise"]:
    print(k, np.asarray(W[k]))
for k in W:
    if not k.startswith("cam_"):
        a=np.asarray(W[k])
        print(k, a.shape, "range", (float(a.min()),float(a.max())), "mean",float(a.mean()),"rms",float(np.sqrt(np.mean(a*a))))
np.savez("/work/source_arrays.npz", **{k:np.asarray(W[k]) for k in W})
