# WHY: Analyze only camera operators and learned filter coefficients, not image activations.
import numpy as np
D = np.load("/work/source_weights.npz")
K = D["conv1_w"]
M = D["cam_gain"][0] * D["cam_mix"]
b = D["cam_blur"]
o = np.arange(-5, 6)
print("camera linear matrix:\n", M)
print("inverse:\n", np.linalg.inv(M))
print("singular values:", np.linalg.svd(M, compute_uv=False))
print("blur sigma:", np.sqrt(np.sum(b*o*o)))
print("DC channel sums for each conv1 filter:")
print(np.round(K.sum(axis=(2,3)), 3))
print("conv1 biases:", D["conv1_b"])
print("filter norm:", np.round(np.linalg.norm(K.reshape(32,-1),axis=1),3))
for ax in (2,3):
    centered = K - K.mean(axis=ax, keepdims=True)
    print("AC energy fraction along axis", ax, np.sum(centered**2)/np.sum(K**2))
print("common-RGB energy fraction:",
      np.sum(K.sum(axis=1)**2)/3/np.sum(K**2))
print("conv1 channel Gram matrix:\n", np.einsum("ochw,odhw->cd", K, K))
print("conv2 outgoing squared norms per conv1 channel:",
      np.round(np.sum(D["conv2_w"]**2, axis=(0,2,3)),3))
