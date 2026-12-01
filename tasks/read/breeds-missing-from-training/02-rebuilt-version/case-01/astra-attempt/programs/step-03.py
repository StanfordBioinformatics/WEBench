# WHY: Analyze first-layer weight directions and least-squares alignment between
# weight tensors only; no images, network outputs, or activations are used.
import numpy as np
a = np.asarray(W["conv1_w"])
b = np.asarray(W["conv1_b"])
dc = a.sum(axis=(2,3))
u, sv, vt = np.linalg.svd(dc, full_matrices=False)
mu = np.linalg.lstsq(dc, -b, rcond=None)[0]
res = b + dc @ mu
print("Color-DC singular values:", sv)
print("Color-DC right singular vectors:\n", vt)
print("Bias/kernel alignment coefficients:", mu)
print("Residual norm / bias norm:", np.linalg.norm(res)/np.linalg.norm(b))
print("Per-input-color kernel energy:", (a*a).sum(axis=(0,2,3)))
print("First-layer channel details: channel, norm, RGB spatial sums, bias")
for j in range(32):
    print(j, np.round(np.linalg.norm(a[j]),4), np.round(dc[j],4),
          round(float(b[j]),4))
