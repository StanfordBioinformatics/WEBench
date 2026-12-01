# WHY: Inspect supplied weight shapes, scales, and matrix spectra to guide a weight-only construction.
import numpy as np, os
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()),float(a.max()),
          "mean/std",float(a.mean()),float(a.std()),"norm",float(np.linalg.norm(a)))
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
for name in ["conv1_w","conv2_w","conv3_w","conv4_w","conv5_w","conv6_w","fc1_w","fc2_w"]:
    a=np.asarray(W[name]).reshape(W[name].shape[0],-1)
    s=np.linalg.svd(a,compute_uv=False)
    print(name, "singular values:", np.round(s[:20],3), "rank energies:", [(r,round(float(np.sum(s[:r]**2)/np.sum(s**2)),3)) for r in [1,4,8,16,32,48] if r<=len(s)])
print("files",os.listdir("/work"))
