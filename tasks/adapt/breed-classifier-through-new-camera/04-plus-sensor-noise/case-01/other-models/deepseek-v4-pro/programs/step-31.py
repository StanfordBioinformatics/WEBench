# WHY: Design 1D inverse filters for the blur kernel to use in conv1.
import numpy as np

h = W['cam_blur']  # length 11
print("h:", h)

def design_inverse_1d(h, L):
    M = len(h) + L - 1
    H = np.zeros((M, L))
    for i in range(L):
        H[i:i+len(h), i] = h
    center = (M - 1) // 2
    target = np.zeros(M)
    target[center] = 1.0
    g, res, rank, s = np.linalg.lstsq(H, target, rcond=None)
    return g

g3 = design_inverse_1d(h, 3)
g5 = design_inverse_1d(h, 5)
print("g3:", g3)
print("g5:", g5)

# Check convolution
conv3 = np.convolve(g3, h, 'full')
conv5 = np.convolve(g5, h, 'full')
print("conv3 shape:", conv3.shape, "center index:", len(conv3)//2)
print("conv3 values around center:", conv3[len(conv3)//2-2 : len(conv3)//2+3])
print("conv5 values around center:", conv5[len(conv5)//2-2 : len(conv5)//2+3])
