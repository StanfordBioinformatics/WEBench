# WHY: Analyze spatial structure of the weights and the blur's frequency response; no images or activations are computed.
import numpy as np
z = np.load("/work/source_arrays.npz")
w = z["conv1_w"]
b = z["cam_blur"]
freq = np.linspace(0, np.pi, 13)
B = np.cos(freq[:, None] * np.arange(-5,6)) @ b
print("Frequency / pi and blur response:", np.column_stack([freq/np.pi, B]))
print("Spatially summed RGB weights per first-layer filter:")
print(np.round(w.sum(axis=(2,3)), 4))
print("Per-filter norms:", np.round(np.linalg.norm(w.reshape(32,-1), axis=1),4))
print("First-layer spatial singular values:", np.linalg.svd(w.reshape(-1,15), compute_uv=False))
print("RGB-summed spatial filters:")
for i in range(32):
    print(i, np.round(w[i].sum(axis=0),3))
for axis, n in [(2,3), (3,5)]:
    a = np.moveaxis(w,axis,-1).reshape(-1,n)
    print("spatial-axis",axis,"Gram:\n",a.T @ a)
