# WHY: Design proper deblur filter g (Wiener, scale so that (g*h) center = 1) and optimal affine color matching (T, b) 
# to map camera distribution to original distribution, then absorb into conv1. Also create synthetic test images for EXECUTE.
import numpy as np
from scipy.ndimage import convolve1d
from scipy.signal import convolve2d
from scipy.linalg import sqrtm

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
h = cam_blur.astype(np.float64)

# 1. Design deblur filter g via Wiener (noise=0.0005) and scale for center=1
L_ft = 64
H_ft = np.fft.rfft(h, n=L_ft)
noise_var = 0.0005  # small noise
G_ft = np.conj(H_ft) / (np.abs(H_ft)**2 + noise_var)
g_full = np.fft.irfft(G_ft, n=L_ft)
mid = L_ft // 2
g = g_full[mid-5:mid+6]  # 11 taps
# Scale g so that (g*h)[center] = 1
gh = np.convolve(g, h, mode='full')
center = len(gh)//2
g = g / gh[center]
print("g (11 taps):", g)
print("(g*h) center after scaling:", np.convolve(g, h, mode='full')[len(np.convolve(g, h, mode='full'))//2])

# 2. Compute optimal affine T, b by matching distributions under uniform p
np.random.seed(999)
N = 200000
p_samples = np.random.rand(N, 3)  # uniform
A = cam_gain * cam_mix
b_centered = p_samples - 0.5
u_samples = 0.5 + b_centered @ A.T
# clip? u is within [0,1] as checked. But add noise? We'll do deterministic for mean/cov.
y_samples = 0.5 * (2.0 * np.clip(u_samples, 0, 1)) ** cam_gamma[None, :]
# Standardized
x_y_samples = 4.0 * y_samples - 2.0
x_p_samples = 4.0 * p_samples - 2.0
mean_x_y = x_y_samples.mean(axis=0)
cov_x_y = np.cov(x_y_samples, rowvar=False)
mean_x_p = x_p_samples.mean(axis=0)
cov_x_p = np.cov(x_p_samples, rowvar=False)
# Optimal T: x_p_est = T @ (x_y - mean_x_y) + mean_x_p
# where T = cov_x_p^{1/2} @ cov_x_y^{-1/2}
cov_x_p_sqrt = sqrtm(cov_x_p)
cov_x_y_inv_sqrt = np.linalg.inv(sqrtm(cov_x_y))
T = cov_x_p_sqrt @ cov_x_y_inv_sqrt
b_vec = mean_x_p - T @ mean_x_y
print("T:\n", T)
print("b_vec:", b_vec)

# 3. Apply T and b to conv1: new_conv1_w[j, d] = sum_c T[c,d] * (g * source_conv1_w[j,c])   (spatial convolution with g)
G2 = np.outer(g, g)  # 11x11
new_conv1_w = np.zeros_like(conv1_w)
for j in range(32):
    for d in range(3):
        temp = np.zeros((3,5), dtype=np.float64)
        for c in range(3):
            temp += T[c, d] * conv1_w[j, c]
        full_conv = convolve2d(temp, G2, mode='full')  # (13,15)
        new_conv1_w[j, d] = full_conv[5:8, 5:10]  # central 3x5
# Bias: new_b[j] = source_b[j] + sum_c (sum_{u,v} source_conv1_w[j,c]) * b_vec[c]  (since b_vec is added to x_p_est before convolution)
# Actually, x_p_est = T (g * x_y) + b_vec. So the extra term in the linear output is sum_c source_conv1_w[j,c] * b_vec[c] (since b_vec is constant per channel, the convolution with the kernel gives b_vec[c] * sum_{u,v} kernel[j,c,u,v]).
new_conv1_b = conv1_b.copy()
for j in range(32):
    extra = 0.0
    for c in range(3):
        extra += b_vec[c] * np.sum(conv1_w[j, c])
    new_conv1_b[j] += extra

print("new_conv1_w min max:", new_conv1_w.min(), new_conv1_w.max())
print("new_conv1_b min max:", new_conv1_b.min(), new_conv1_b.max())

# Save candidate5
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
np.savez('/work/candidate5.npz', **answer)
print("Saved candidate5.npz")
