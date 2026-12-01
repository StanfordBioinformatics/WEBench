# WHY: Analyze camera conditioning and convolution kernels only; no images or network activations are computed.
import numpy as np
D = np.load("/work/source_arrays.npz")
A = D["cam_gain"][0] * D["cam_mix"]
gamma = D["cam_gamma"]
print("Linear colour operator:\n", A)
print("Row sums:", A.sum(axis=1))
print("Singular values:", np.linalg.svd(A, compute_uv=False))
print("Mid-grey inverse Jacobian:\n", np.linalg.inv(np.diag(gamma) @ A))
t = np.arange(-5,6)
blur = D["cam_blur"]
print("Blur std:", np.sqrt(np.sum(t*t*blur)))
print("Linear sensor noise std at mid-grey:", np.sqrt(D["cam_noise"][0]**2 + .5*D["cam_noise"][1]**2))
K = D["conv1_w"]
dc = K.sum(axis=(2,3))
for i in range(32):
    total = np.linalg.norm(K[i])
    luma = K[i].sum(axis=0)/np.sqrt(3)
    print(i, "norm", np.round(total,3), "DC", np.round(dc[i],3),
          "luma fraction", np.round(np.linalg.norm(luma)**2/total**2,3))
print("Channel Gram:\n", np.einsum("oihw,ojhw->ij", K,K))
print("Spatial mean of energy:\n", np.sum(K*K, axis=(0,1)))
print("conv2 channel input norms", np.round(np.sqrt(np.sum(D["conv2_w"]**2,axis=(0,2,3))),3))
