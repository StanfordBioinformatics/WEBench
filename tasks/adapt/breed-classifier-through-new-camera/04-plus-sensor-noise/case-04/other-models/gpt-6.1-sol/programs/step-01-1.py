# WHY: Inspect the supplied camera and weight arrays to design analytic camera compensation.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in ["cam_mix", "cam_gain", "cam_gamma", "cam_blur", "cam_noise"]:
    print(k, np.asarray(W[k]))
for k in W:
    if not k.startswith("cam_"):
        a=np.asarray(W[k])
        print(k, a.shape, "range", (float(a.min()),float(a.max())), "mean",float(a.mean()),"rms",float(np.sqrt(np.mean(a*a))))
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
