# WHY: Design and test a candidate with deblurring + color inverse, then measure mean logit difference to correct fc2_b.
import numpy as np
from scipy.signal import convolve2d

# Use W from environment
conv1_w_src = W['conv1_w']
conv1_b_src = W['conv1_b']
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']
cam_blur = W['cam_blur']

# 1D inverse filters
h = cam_blur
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
deblur_2d = np.outer(g3, g5)  # (3,5)

# Color inverse matrix A
M_inv = np.linalg.inv(cam_mix)
Gamma_inv = np.diag(1.0 / cam_gamma)
A = (1.0 / cam_gain) * M_inv @ Gamma_inv  # (3,3)

# Compose kernels: for each o, k, compute full convolution of W_src[o,i] with deblur_2d, sum with A.
new_conv1_w = np.zeros_like(conv1_w_src)
for o in range(32):
    for k in range(3):
        full = np.zeros((5, 9))
        for i in range(3):
            conv = convolve2d(conv1_w_src[o, i, :, :], deblur_2d, mode='full')
            full += A[i, k] * conv
        # extract center 3x5
        new_conv1_w[o, k, :, :] = full[1:4, 2:7]

new_conv1_b = conv1_b_src.copy()

# Save candidate
new_weights = {}
for name, arr in W.items():
    if name.startswith('cam_'):
        continue
    if name == 'conv1_w':
        new_weights[name] = new_conv1_w.astype(np.float64)
    elif name == 'conv1_b':
        new_weights[name] = new_conv1_b.astype(np.float64)
    else:
        new_weights[name] = arr.astype(np.float64)

np.savez('/work/answer_deblur.npz', **new_weights)
print("Saved deblur candidate.")
