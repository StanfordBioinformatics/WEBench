# WHY: Display weight kernels that dominate the structural contractions; no inputs are processed.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=140)
for i in [0,2,9,13,20,24,27]:
    f=W["conv1_w"][i]
    print("\nconv1 filter",i,"RGB sums",f.sum(axis=(1,2)))
    print("luminance kernel (RGB sum):\n",f.sum(axis=0))
    print("red-blue kernel:\n",f[0]-f[2])
# Bias and outgoing norms can indicate structural bottlenecks without assuming activations.
for i in [5,6]:
    a=W[f"conv{i}_w"].reshape(W[f"conv{i}_w"].shape[0],-1)
    print("conv",i,"singular values",np.linalg.svd(a,compute_uv=False)[:12])
