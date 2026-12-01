# WHY: Examine spatial and colour structure of kernels using only weight algebra.
import numpy as np
S=np.load("/work/source_weights.npz")
w=S["conv1_w"]
np.set_printoptions(precision=3,suppress=True,linewidth=160)
lum=w.sum(axis=1)
print("Luminance (sum of RGB) kernels:")
for i in range(32):
    print(i, "\n",lum[i])
print("Spatial RGB-decomposed energy (common mode; colour differences):")
common=w.mean(axis=1,keepdims=True)
print(np.sum(3*common**2,axis=(1,2,3)))
print(np.sum((w-common)**2,axis=(1,2,3)))
u,sv,vh=np.linalg.svd(w.reshape(-1,15),full_matrices=False)
print("Spatial principal values:",sv)
print("First 8 spatial directions:\n",vh[:8].reshape(8,3,5))
print("conv2 input-channel norm:",np.sqrt(np.sum(S["conv2_w"]**2,axis=(0,2,3))))
print("Horizontal luminance gain per filter:\n",lum.sum(axis=1))
print("Vertical luminance gain per filter:\n",lum.sum(axis=2))
