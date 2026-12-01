# WHY: Analyze camera conditioning and first-layer filter geometry, using weights only.
import numpy as np
S = np.load("/work/source_arrays.npz")
K = S["conv1_w"]
M = S["cam_gain"][0] * S["cam_mix"]
h = S["cam_blur"]
print("Colour singular values:", np.linalg.svd(M, compute_uv=False))
print("Inverse colour matrix:\n", np.linalg.inv(M))
print("Blur variance:", np.sum(h*np.arange(-5,6)**2))
print("Camera pre-response bounds:", .5-.5*M.sum(1), .5+.5*M.sum(1))
for i in range(32):
    d = K[i].sum((1,2))
    e = np.linalg.norm(K[i])
    lum = K[i].sum(0)
    print(i, "bias %.4f"%S["conv1_b"][i],
          "norm %.4f"%e, "DC", np.round(d,4),
          "luma fraction %.3f"%(np.linalg.norm(lum)/np.sqrt(3)/e))
print("Selected luminance kernels:")
for i in range(0,32,2):
    print(i, np.round(K[i].sum(0),3))
