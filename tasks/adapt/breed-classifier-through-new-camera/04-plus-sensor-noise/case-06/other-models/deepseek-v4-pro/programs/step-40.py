# WHY: Correct candidate6's sharpening filter: s = delta + alpha*(delta - h) with alpha = sigma^2/2, no normalization.
# Also try scaling alpha to maximize (s*h) center.
import numpy as np
from scipy.signal import convolve2d, convolve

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

# M = A^{-1} diag(1/gamma)
A = cam_gain * cam_mix
A_inv = np.linalg.inv(A)
M = A_inv @ np.diag(1.0 / cam_gamma)
print("M:\n", M)

# Compute sigma of blur
L = len(h)
x = np.arange(L) - (L-1)/2
var = np.sum(h * x**2)
sigma = np.sqrt(var)
print("sigma:", sigma)

# Unsharp mask filter s = delta + alpha*(delta - h)
# We want s such that (s * h) approximates delta.
# For Gaussian blur, optimal alpha = sigma^2/2. We'll also try scaling alpha to maximize (s*h)[center].
alpha = sigma**2 / 2.0
print("alpha initial:", alpha)

# Define s for a given alpha
def make_s(alpha):
    s = -alpha * h
    s[L//2] += (1 + alpha)
    return s

# Compute (s*h) center and find alpha that makes center = 1 (if possible)
def sh_center(alpha):
    s = make_s(alpha)
    sh = np.convolve(s, h, mode='full')
    return sh[len(sh)//2]

# Simple line search for alpha that makes sh_center = 1
# Since sh_center is linear in alpha? Let's check.
# s*h = (delta + alpha*(delta - h)) * h = h + alpha*(h - h*h). The center is h_center? Actually h has center? h is symmetric, its center is the maximum (at index 5). The convolution (h*h) center is sum h^2? Not exactly.
# Let's compute for a few alphas and find the one that gives center closest to 1.
best_alpha = alpha
best_dist = abs(sh_center(alpha) - 1.0)
for a in np.linspace(0.5, 5.0, 100):
    d = abs(sh_center(a) - 1.0)
    if d < best_dist:
        best_dist = d
        best_alpha = a
print("best_alpha:", best_alpha, "center:", sh_center(best_alpha))

s = make_s(best_alpha)
print("s sum:", s.sum())
print("s kernel:", s)
sh = np.convolve(s, h, mode='full')
print("(s*h) center:", sh[len(sh)//2])

# Build 2D separable filter S2 = outer(s, s)
S2 = np.outer(s, s)

# Modify conv1_w
new_conv1_w = np.zeros_like(conv1_w)
for j in range(32):
    for d in range(3):
        temp = np.zeros((3,5), dtype=np.float64)
        for c in range(3):
            temp += M[c, d] * conv1_w[j, c]
        full_conv = convolve2d(temp, S2, mode='full')
        new_conv1_w[j, d] = full_conv[5:8, 5:10]

# Bias unchanged (since s sum = 1, M maps 0 to 0)
new_conv1_b = conv1_b.copy()

print("new_conv1_w min max:", new_conv1_w.min(), new_conv1_w.max())
print("new_conv1_b min max:", new_conv1_b.min(), new_conv1_b.max())

# Save candidate9
answer = {}
for name in ['conv1_w','conv1_b','conv2_w','conv2_b','conv3_w','conv3_b',
             'conv4_w','conv4_b','conv5_w','conv5_b','conv6_w','conv6_b',
             'attn_q','fc1_w','fc1_b','fc2_w','fc2_b']:
    if name == 'conv1_w':
        answer[name] = new_conv1_w
    elif name == 'conv1_b':
        answer[name] = new_conv1_b
    else:
        answer[name] = W[name].copy()
np.savez('/work/candidate9.npz', **answer)
print("Saved candidate9.npz")
