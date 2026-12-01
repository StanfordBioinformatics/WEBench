# WHY: Inspect the supplied weight tensors and their spectra; no network is evaluated.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()), "mean/std",float(a.mean()),float(a.std()))
os.makedirs("/work", exist_ok=True)
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
for k in ["conv1_w","conv2_w","conv3_w","conv4_w","conv5_w","conv6_w","fc1_w","fc2_w"]:
    a=np.asarray(W[k]).reshape(W[k].shape[0],-1)
    s=np.linalg.svd(a, compute_uv=False)
    print(k, "singulars", np.round(s[:20],3), "energy at half",np.sum(s[:len(s)//2]**2)/np.sum(s*s))
