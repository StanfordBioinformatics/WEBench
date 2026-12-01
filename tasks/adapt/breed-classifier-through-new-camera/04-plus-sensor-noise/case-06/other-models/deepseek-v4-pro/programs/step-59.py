# WHY: Design proper Wiener deblur filter g via regularized least squares in spatial domain with correct centering,
# then absorb with M = A^{-1} diag(1/gamma) into conv1.
import numpy as np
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
cam_blur = W['cam_blur'] / W['cam_blur'].sum()
cam_noise = W['cam_noise']

h = cam_blur.astype(np.float64)  # length 11
L = len(h)

# 1. Color matrix M = A^{-1} diag(1/gamma)
A_mat = cam_gain * cam_mix
A_inv = np.linalg.inv(A_mat)
M = A_inv @ np.diag(1.0 / cam_gamma)  # (3,3)
print("M:\n", M)

# 2. Design symmetric deblur filter g (11 taps) via regularized least squares
# Build convolution matrix H_full: (2L-1, L)
H_full = np.zeros((2*L-1, L))
for i in range(L):
    H_full[i:i+L, i] = h
# Target delta
d = np.zeros(2*L-1)
d[L-1] = 1.0  # center index = 10

# Regularization parameter based on noise
noise_var = 0.0876  # worst channel noise variance in x_b_est (computed earlier)
signal_var = 1.33   # typical variance of standardized natural images
lam = noise_var / signal_var  # ~0.066
print("lambda:", lam)

# Solve with regularization: (H^T H + lam I) g = H^T d
HTH = H_full.T @ H_full
reg = lam * np.eye(L)
g_est = np.linalg.solve(HTH + reg, H_full.T @ d)
print("g_est sum:", g_est.sum())
# g_est should be symmetric; enforce symmetry by averaging with flipped version
g_sym = (g_est + g_est[::-1]) / 2.0
print("g_sym sum:", g_sym.sum())
# Normalize to sum=1 to preserve constant signals
g = g_sym / g_sym.sum()
print("g sum:", g.sum())
print("g:", g)

# Check g * h
gh = np.convolve(g, h, mode='full')
center_val = gh[len(gh)//2]
print("(g*h) center:", center_val)
print("(g*h) max:", gh.max())

# 3. Build 2D separable filter G2 = outer(g, g)
G2 = np.outer(g, g)  # (11,11)

# 4. Modify conv1_w
new_conv1_w = np.zeros_like(conv1_w)
for j in range(32):
    for d in range(3):  # new input channel
        # temp = sum_c M[c,d] * old_conv1_w[j,c]
        temp = np.zeros((3,5), dtype=np.float64)
        for c in range(3):
            temp += M[c, d] * conv1_w[j, c]
        # Convolve temp with G2 (full), then take central 3x5
        full_conv = convolve2d(temp, G2, mode='full')  # shape (3+11-1, 5+11-1) = (13,15)
        # Central 3x5: rows 5,6,7; cols 5,6,7,8,9
        new_conv1_w[j, d] = full_conv[5:8, 5:10]

# 5. Bias unchanged (no constant offset)
new_conv1_b = conv1_b.copy()

print("new_conv1_w min max:", new_conv1_w.min(), new_conv1_w.max())
print("new_conv1_b min max:", new_conv1_b.min(), new_conv1_b.max())

# Check magnitude limit
assert np.all(np.abs(new_conv1_w) < 1e6)
assert np.all(np.abs(new_conv1_b) < 1e6)

# Save candidate_final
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
np.savez('/work/answer.npz', **answer)
print("Saved answer.npz")
