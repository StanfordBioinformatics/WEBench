# WHY: Analyze first-layer weight geometry and the camera's linear blur operator, without evaluating a network.
import numpy as np
d = np.load("/work/source_arrays.npz")
K = d["conv1_w"]
B = d["cam_blur"]
g = d["cam_gain"][0]
M = d["cam_mix"]
print("Colour operator:", g*M)
print("Colour condition number:", np.linalg.cond(M))
print("Blur tap sum:", B.sum(), "variance:", B @ np.arange(-5,6)**2)
for f in [0, .0625, .125, .1875, .25, .375, .5]:
    h = B @ np.cos(2*np.pi*f*np.arange(-5,6))
    print("frequency", f, "1D blur response", h)
print("Filters: norm, three colour sums, spatial-sum norm / sqrt(15) / weight norm")
for i in range(32):
    sums = K[i].sum(axis=(1,2))
    print(i, np.round(np.linalg.norm(K[i]),4), np.round(sums,4),
          np.round(np.linalg.norm(sums)/(np.sqrt(15)*np.linalg.norm(K[i])),4))
print("Luminance kernels, first 16:")
print(np.round(K[:16].sum(axis=1),3))
print("Conv1 flattened singular values:", np.linalg.svd(K.reshape(32,-1),compute_uv=False))
