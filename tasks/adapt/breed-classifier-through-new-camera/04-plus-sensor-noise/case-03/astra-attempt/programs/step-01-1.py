# WHY: Inspect supplied camera parameters and weight statistics to design an analytic camera correction.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in ("cam_mix", "cam_gain", "cam_gamma", "cam_blur", "cam_noise"):
    print(k, np.asarray(W[k]))
for k in ("conv1_w","conv1_b","conv2_w","conv2_b","conv3_w","conv3_b"):
    a=np.asarray(W[k])
    print(k, a.shape, "range", (a.min(),a.max()), "norm",np.linalg.norm(a))
print("conv1 channel sums per filter:")
print(np.asarray(W["conv1_w"]).sum(axis=(2,3)))
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
