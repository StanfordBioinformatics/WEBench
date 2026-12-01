# WHY: Inspect the supplied arrays and camera parameters to derive an analytic adaptation.
import os
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in ['cam_mix', 'cam_gain', 'cam_gamma', 'cam_blur', 'cam_noise']:
    print(name, np.asarray(W[name]))
for name in ['conv1_w','conv1_b','conv2_w','conv2_b','conv3_w','conv3_b','conv4_w','conv4_b','conv5_w','conv5_b','conv6_w','conv6_b','attn_q','fc1_w','fc1_b','fc2_w','fc2_b']:
    a=np.asarray(W[name])
    print(name, a.shape, "range", (a.min(), a.max()), "rms", np.sqrt(np.mean(a*a)))
os.makedirs('/work', exist_ok=True)
np.savez('/work/source_arrays.npz', **{k:np.asarray(W[k]) for k in W.keys()})
