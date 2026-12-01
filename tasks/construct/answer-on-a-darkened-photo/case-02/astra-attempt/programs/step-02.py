# WHY: Inspect supplied tensors and weight-matrix spectra to guide a weight-only construction.
import numpy as np, os
os.makedirs("/work", exist_ok=True)
print(type(W), list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
for k in ["conv1_w","conv2_w","conv3_w","conv4_w","conv5_w","conv6_w","fc1_w","fc2_w"]:
    a=np.asarray(W[k]).reshape(W[k].shape[0],-1)
    s=np.linalg.svd(a, compute_uv=False)
    print(k, "singulars", np.round(s[:20],3),
          "energy at half",np.sum(s[:len(s)//2]**2)/np.sum(s*s))
