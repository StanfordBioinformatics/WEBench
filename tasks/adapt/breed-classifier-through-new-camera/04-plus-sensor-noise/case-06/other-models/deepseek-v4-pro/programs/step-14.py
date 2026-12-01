# WHY: Design deblur filter g via regularized least squares (smoothness prior) to invert h without excessive amplification.
import numpy as np
from scipy.linalg import solve
from scipy.signal import convolve2d

# Load source weights
conv1_w = W['conv1_w'].copy()
conv1_b = W['conv1_b'].copy()
conv2_w = W['conv2_w'].copy()
conv2_b = W['conv2_b'].copy()
conv3_w = W['conv3_w'].copy()
conv3_b = W['conv3_b'].copy()
conv4_w = W['conv4_w'].copy()
conv4_b = W['conv4_b'].copy()
conv5_w = W['conv5_w'].copy()
conv5_b = W['conv5_b'].copy()
conv6_w = W['conv6_w'].copy()
conv6_b = W['conv6_b'].copy()
attn_q = W['attn_q'].copy()
fc1_w = W['fc1_w'].copy()
fc1_b = W['fc1_b'].copy()
fc2_w = W['fc2_w'].copy()
fc2_b = W['fc2_b'].copy()

cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']
cam_blur = W['cam_blur']

h = cam_blur.astype(np.float64)
h = h / h.sum()
L = len(h)  # 11

# Build convolution matrix H (21 x 11) for full convolution
H = np.zeros((2*L-1, L))
for i in range(L):
    H[i:i+L, i] = h

# Target delta: center 1, rest 0
d = np.zeros(2*L-1)
d[L-1] = 1.0

# Build regularization matrix D (10 x 11) for first differences
D = np.zeros((L-1, L))
for i in range(L-1):
    D[i, i] = -1
    D[i, i+1] = 1

# Regularization parameter: chosen to balance fit and smoothness
lam = 0.05  # trial value

# Normal equations: (H^T H + lam D^T D) g = H^T d
A_mat = H.T @ H + lam * (D.T @ D)
b_vec = H.T @ d
g = solve(A_mat, b_vec, assume_a='pos')

print("g:", g)
print("g sum:", g.sum())
# Check convolution
gh = np.convolve(g, h, mode='full')
center = len(gh)//2
print("(g*h) center:", gh[center])
print("(g*h) max:", gh.max())
print("(g*h) side lobe max (excluding center):", np.max(np.abs(gh[np.arange(len(gh)) != center])))
print("g max abs:", np.max(np.abs(g)))

# Build 2D separable filter G2 = outer(g, g)
G2 = np.outer(g, g)

# Color matrix
A = cam_gain * cam_mix
A_inv = np.linalg.inv(A)
D_mat = np.diag(1.0 / cam_gamma)
M = A_inv @ D_mat  # (3,3)
print("M:\n", M)

# Modify conv1_w
new_conv1_w = np.zeros_like(conv1_w)
for j in range(32):
    for d in range(3):
        temp = np.zeros((3,5), dtype=np.float64)
        for c in range(3):
            temp += M[c, d] * conv1_w[j, c]
        # Convolve temp with G2 (full), take central 3x5
        full_conv = convolve2d(temp, G2, mode='full')  # (13,15)
        central = full_conv[5:8, 5:10]  # central 3x5
        new_conv1_w[j, d] = central

new_conv1_b = conv1_b.copy()

print("new_conv1_w min max:", new_conv1_w.min(), new_conv1_w.max())

# Save candidate3
answer = {
    'conv1_w': new_conv1_w,
    'conv1_b': new_conv1_b,
    'conv2_w': conv2_w,
    'conv2_b': conv2_b,
    'conv3_w': conv3_w,
    'conv3_b': conv3_b,
    'conv4_w': conv4_w,
    'conv4_b': conv4_b,
    'conv5_w': conv5_w,
    'conv5_b': conv5_b,
    'conv6_w': conv6_w,
    'conv6_b': conv6_b,
    'attn_q': attn_q,
    'fc1_w': fc1_w,
    'fc1_b': fc1_b,
    'fc2_w': fc2_w,
    'fc2_b': fc2_b,
}
np.savez('/work/candidate3.npz', **answer)
print("Saved candidate3.npz")
