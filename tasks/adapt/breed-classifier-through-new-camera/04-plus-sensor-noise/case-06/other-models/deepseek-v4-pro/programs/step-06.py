# WHY: Build candidate with improved deblur filter (Wiener, eps=0.01) and correct loops.
import numpy as np
from scipy.signal import convolve2d
from scipy.ndimage import convolve1d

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
cam_noise = W['cam_noise']

# 1. Color matrix A and its inverse
A = cam_gain * cam_mix
A_inv = np.linalg.inv(A)
# Linearized inverse gamma scaling per channel: 1/gamma
inv_gamma = 1.0 / cam_gamma
M = A_inv @ np.diag(inv_gamma)  # (3,3)
print("M:\n", M)

# 2. Deblur filter g (length 11)
h = cam_blur.astype(np.float64)
h = h / h.sum()
L = 64
H_ft = np.fft.rfft(h, n=L)
eps = 0.01  # Wiener regularization
G_ft = np.conj(H_ft) / (np.abs(H_ft)**2 + eps)
g_full = np.fft.irfft(G_ft, n=L)
mid = L // 2
g = g_full[mid-5:mid+6]  # central 11 taps
# Normalize sum to 1 (preserves constant)
g = g / g.sum()
print("g sum:", g.sum())
# Check g * h
conv_gh = np.convolve(g, h, mode='full')
center = len(conv_gh)//2
print("(g*h) center:", conv_gh[center])
print("g max abs:", np.max(np.abs(g)))

# 3. Build 2D deblur filter G2 = outer(g, g)
G2 = np.outer(g, g)  # (11,11)

# 4. Modify conv1_w
new_conv1_w = np.zeros_like(conv1_w)
for j in range(32):
    for d in range(3):  # new input channel
        temp = np.zeros((3,5), dtype=np.float64)
        for c in range(3):  # old input channel
            temp += M[c, d] * conv1_w[j, c]
        # Convolve temp with G2 (full), take central 3x5
        full_conv = convolve2d(temp, G2, mode='full')  # (13,15)
        central = full_conv[5:8, 5:10]  # central 3x5
        new_conv1_w[j, d] = central

new_conv1_b = conv1_b.copy()

print("new_conv1_w min max:", new_conv1_w.min(), new_conv1_w.max())
print("new_conv1_b min max:", new_conv1_b.min(), new_conv1_b.max())

# Save candidate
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
np.savez('/work/candidate.npz', **answer)
print("Saved candidate.npz")
