# WHY: Compute weight-only filter statistics and low-rank reconstruction spectra.
import numpy as np
from scipy.signal import convolve2d
S = np.load("/work/source_weights.npz")
A, B = S["w1"], S["w2"]
print("first-layer filters:")
for i in range(8):
    print(i, "bias", round(S["b1"][i],4),
          "L1", round(np.abs(A[i]).sum(),4),
          "L2", round(np.linalg.norm(A[i]),4),
          "RGB DC", np.round(A[i].sum((1,2)),4),
          "height-separation sv", np.round(np.linalg.svd(A[i].transpose(1,0,2).reshape(3,9),compute_uv=False),4))
print("w1 arrays", np.round(A,3))
print("head difference (class1-class0):", S["head"][:,1]-S["head"][:,0])
print("conv2 input importance", np.sqrt(np.sum(B**2,(0,2,3))))
print("conv2 per-output DC across input channels:\n", np.round(B.sum((2,3)),3))
print("conv2 output norms", np.linalg.norm(B.reshape(12,-1),axis=1))
P = np.empty((8,3,4,4))
for o in range(8):
    for c in range(3):
        P[o,c] = convolve2d(A[o,c],np.ones((2,2))/4)
M = P.transpose(0,2,1,3).reshape(32,12)
u,s,v = np.linalg.svd(M, full_matrices=False)
print("pool-folded singular values",s)
print("rank8 relative residual",np.sqrt(np.sum(s[8:]**2)/np.sum(s**2)))
np.save("/work/pool1_kernel.npy",P)
