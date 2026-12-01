# WHY: Analyze first-layer kernel structure and the known camera operator, without evaluating any network.
import numpy as np
z = np.load("/work/source_arrays.npz")
K = z["conv1_w"]
A = z["cam_mix"] * z["cam_gain"][0]
gam = z["cam_gamma"]
blur = z["cam_blur"]
offsets = np.arange(-5, 6)
print("blur standard deviation:", np.sqrt(np.dot(blur, offsets**2)))
print("first-layer singular values:", np.linalg.svd(K.reshape(32,-1), compute_uv=False))
dc = K.sum(axis=(2,3))
print("filter: norm, RGB DC sums")
for j in range(32):
    print(j, round(float(np.linalg.norm(K[j])),4), np.round(dc[j],4))
print("camera linearization at midgrey:", np.diag(gam) @ A)
print("inverse midgrey linearization:", np.linalg.inv(np.diag(gam) @ A))
print("standardized sensor noise at midgrey:",
      4*np.sqrt(z["cam_noise"][0]**2 + .5*z["cam_noise"][1]**2))
print("first-layer biases:", z["conv1_b"])
