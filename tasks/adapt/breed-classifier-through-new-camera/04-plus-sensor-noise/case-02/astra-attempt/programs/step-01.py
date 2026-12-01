# WHY: Inspect the supplied camera and weight statistics to design a weight-only camera correction.
import numpy as np
for k in ("cam_mix","cam_gain","cam_gamma","cam_blur","cam_noise"):
    print(k, np.asarray(W[k]))
for k in W:
    if not k.startswith("cam_"):
        a=np.asarray(W[k])
        print(k, a.shape, "range", (a.min(),a.max()), "mean/std", (a.mean(),a.std()))
m=np.asarray(W["cam_mix"])
print("mix singular values",np.linalg.svd(m,compute_uv=False))
a=np.asarray(W["conv1_w"])
print("conv1 spatial sums per channel\n",a.sum((2,3)))
print("conv1 norms",np.linalg.norm(a.reshape(32,-1),axis=1))
print("conv1 bias",W["conv1_b"])
