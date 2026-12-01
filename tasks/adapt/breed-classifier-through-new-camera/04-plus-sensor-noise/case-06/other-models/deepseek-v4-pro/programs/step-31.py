# WHY: Design candidate6 using linearized camera inverse: M = A^{-1} diag(1/gamma), sharpening filter s = (1+alpha) delta - alpha h with alpha = sigma^2/2.
import numpy as np
from scipy.signal import convolve2d, convolve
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
cam_blur = W['cam_blur'].astype(np.float64)
h = cam_blur / cam_blur.sum()

# 1. M = A^{-1} diag(1/gamma)
A = cam_gain * cam_mix
A_inv = np.linalg.inv(A)
M = A_inv @ np.diag(1.0 / cam_gamma)  # (3,3)
print("M:\n", M)

# 2. Sharpening filter s
# compute sigma from h
L = len(h)
x = np.arange(L) - (L-1)/2
var = np.sum(h * x**2)
sigma = np.sqrt(var)
alpha = sigma**2 / 2.0
print("sigma:", sigma, "alpha:", alpha)

s = -alpha * h
s[L//2] += (1 + alpha)  # add (1+alpha) to center
# Ensure s sums to 1
s = s / s.sum()
print("s sum:", s.sum())
print("s kernel:", s)

# Check s * h
sh = np.convolve(s, h, mode='full')
center = len(sh)//2
print("(s*h) center:", sh[center])
print("s*h max:", sh.max())

# 3. 2D separable sharpening filter S2 = outer(s, s)
S2 = np.outer(s, s)  # (11,11)

# 4. Modify conv1_w
new_conv1_w = np.zeros_like(conv1_w)
for j in range(32):
    for d in range(3):
        temp = np.zeros((3,5), dtype=np.float64)
        for c in range(3):
            temp += M[c, d] * conv1_w[j, c]
        # Convolve temp with S2 (full), take central 3x5
        full_conv = convolve2d(temp, S2, mode='full')  # (13,15)
        new_conv1_w[j, d] = full_conv[5:8, 5:10]

# Bias unchanged (since linear transform maps 0 to 0)
new_conv1_b = conv1_b.copy()

print("new_conv1_w min max:", new_conv1_w.min(), new_conv1_w.max())
print("new_conv1_b min max:", new_conv1_b.min(), new_conv1_b.max())

# Save candidate6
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
np.savez('/work/candidate6.npz', **answer)
print("Saved candidate6.npz")
