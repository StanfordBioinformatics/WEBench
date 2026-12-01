# WHY: Generate a large synthetic dataset (500 images) with varied content (1/f noise, uniform, Gaussian), apply camera with random noise draws,
# compute source conv1 pre-activations, and solve for new conv1_w and _b using ridge regression toward the analytic solution (candidate6).
import numpy as np
from scipy.ndimage import convolve1d
from scipy.signal import convolve2d

# Source conv1 weights
W_orig = W['conv1_w'].copy()  # (32,3,3,5)
b_orig = W['conv1_b'].copy()  # (32,)

# Camera parameters
cam_blur = W['cam_blur'].astype(np.float64) / W['cam_blur'].sum()
h = cam_blur
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']
A_mat = cam_gain * cam_mix
noise0 = W['cam_noise'][0]
noise1 = W['cam_noise'][1]

# Generate synthetic images
np.random.seed(42)
n_img = 500
size = 64
channels = 3
p_imgs = np.empty((n_img, channels, size, size), dtype=np.float64)
for i in range(n_img):
    # Mix of different image types
    r = np.random.rand()
    for c in range(channels):
        if r < 0.33:
            # 1/f^2 spectrum
            phase = np.random.rand(size, size) * 2 * np.pi
            fy = np.fft.fftfreq(size).reshape(-1, 1)
            fx = np.fft.fftfreq(size).reshape(1, -1)
            freq = np.sqrt(fx**2 + fy**2)
            freq[0,0] = 1.0
            mag = 1.0 / (freq**2 + 0.02)
            F = mag * np.exp(1j * phase)
            img = np.fft.ifft2(F).real
        elif r < 0.66:
            # Uniform random
            img = np.random.rand(size, size)
        else:
            # Gaussian random field (smoothed)
            from scipy.ndimage import gaussian_filter
            x = np.random.randn(size, size)
            img = gaussian_filter(x, sigma=2.0)
        # Normalize to [0,1]
        img_min = img.min()
        img_max = img.max()
        if img_max > img_min:
            img = (img - img_min) / (img_max - img_min)
        else:
            img = np.full_like(img, 0.5)
        p_imgs[i, c] = img

print("Generated synthetic images.")

# Apply camera with noise (different noise draw per image)
def apply_camera_with_noise(p_imgs, noise_draws):
    N, C, H, W = p_imgs.shape
    y = np.empty_like(p_imgs)
    for i in range(N):
        # Blur
        b = np.empty_like(p_imgs[i])
        for c in range(C):
            pad = 5
            p_pad = np.pad(p_imgs[i,c], pad, mode='reflect')
            temp = convolve1d(p_pad, h, axis=0, mode='constant')
            temp = convolve1d(temp, h, axis=1, mode='constant')
            b[c] = temp[pad:-pad, pad:-pad]
        # Color mix + gain
        b_centered = b - 0.5
        b_flat = b_centered.transpose(1,2,0).reshape(-1,3)
        u_flat = b_flat @ A_mat.T + 0.5
        u = u_flat.reshape(H, W, 3).transpose(2,0,1)
        # Noise
        noise_std = np.sqrt(noise0**2 + noise1**2 * u)
        v = np.clip(u + noise_draws[i] * noise_std, 0.0, 1.0)
        # Gamma
        for c in range(C):
            y[i,c] = 0.5 * (2.0 * v[c]) ** cam_gamma[c]
    return y

np.random.seed(999)
noise_draws = np.random.randn(n_img, channels, size, size)
y_imgs = apply_camera_with_noise(p_imgs, noise_draws)

# Standardize
x_p = 4.0 * p_imgs - 2.0
x_y = 4.0 * y_imgs - 2.0

# Extract patches (stride 2 for conv1 output positions)
patch_radius_h = 1
patch_radius_w = 2
X_patches = []  # camera patches (flattened, 45 elements)
Y_targets = [[] for _ in range(32)]  # source conv1 pre-activations

for i in range(n_img):
    for hh in range(patch_radius_h, size - patch_radius_h, 2):
        for ww in range(patch_radius_w, size - patch_radius_w, 2):
            patch_y = x_y[i, :, hh-1:hh+2, ww-2:ww+3]  # (3,3,5)
            patch_p = x_p[i, :, hh-1:hh+2, ww-2:ww+3]
            # Source conv1 pre-activation
            z = np.tensordot(W_orig, patch_p, axes=([1,2,3],[0,1,2])) + b_orig  # (32,)
            X_patches.append(patch_y.flatten())
            for j in range(32):
                Y_targets[j].append(z[j])

X = np.array(X_patches)  # (N_patches, 45)
print(f"Number of patches: {X.shape[0]}")

# Compute analytic initial weights from candidate6 (for ridge prior)
# M from linearization
A_inv = np.linalg.inv(A_mat)
M_analytic = A_inv @ np.diag(1.0 / cam_gamma)  # (3,3)
# g_analytic: unsharp mask with alpha=5.0 (from candidate6, but we'll use the one that gave 10/16)
# Let's recompute the g from candidate6: alpha = 5.0? Actually candidate6 used alpha=sigma^2/2? Wait, I need to check candidate6 code.
# In candidate6 block: alpha = sigma^2 / 2.0 = 0.6037, then s = delta + alpha*(delta - h), then normalized.
# But in candidate9 I did line search and got alpha=5.0. Let's use the candidate6 design:
L = len(h)
sigma = np.sqrt(np.sum(h * (np.arange(L) - (L-1)/2)**2))
alpha = sigma**2 / 2.0  # 0.6037
s = -alpha * h
s[L//2] += (1 + alpha)
s = s / s.sum()
g_analytic = s
print("g_analytic sum:", g_analytic.sum())

# Build initial conv1_w from M_analytic and g_analytic
G2_analytic = np.outer(g_analytic, g_analytic)
W_init = np.zeros_like(W_orig)
for j in range(32):
    for d in range(3):
        temp = np.zeros((3,5), dtype=np.float64)
        for c in range(3):
            temp += M_analytic[c, d] * W_orig[j, c]
        full_conv = convolve2d(temp, G2_analytic, mode='full')
        W_init[j, d] = full_conv[5:8, 5:10]
b_init = b_orig.copy()

print("W_init min max:", W_init.min(), W_init.max())

# Ridge regression: minimize ||X @ W + b - Y||^2 + lambda * (||W - W_init||^2 + ||b - b_init||^2)
# We'll solve per output channel.
lambda_reg = 0.1  # regularization strength

new_W = np.zeros_like(W_orig)
new_b = np.zeros(32)

# For each output channel j, we have target vector y_j of length N.
# Design matrix: X_aug = [X, 1] (N, 46)
# We want to solve (X_aug^T X_aug + lambda I) * [w; b] = X_aug^T y_j + lambda * [w_init; b_init]
X_aug = np.hstack([X, np.ones((X.shape[0], 1))])
# Precompute X_aug^T X_aug
XTX = X_aug.T @ X_aug
# Add regularization
XTX_reg = XTX + lambda_reg * np.eye(46)
# Precompute X_aug^T for speed? We'll solve per channel.

for j in range(32):
    y_j = np.array(Y_targets[j])
    XTy = X_aug.T @ y_j
    # Add prior term: lambda * [w_init_j; b_init_j]
    w_init_flat = W_init[j].flatten()
    b_init_j = b_init[j]
    prior = np.concatenate([w_init_flat, [b_init_j]])
    rhs = XTy + lambda_reg * prior
    coeff = np.linalg.solve(XTX_reg, rhs)
    new_W[j] = coeff[:45].reshape(3, 3, 5)
    new_b[j] = coeff[45]
    if j % 8 == 0:
        print(f"  Channel {j}: coeff range [{coeff.min():.4f}, {coeff.max():.4f}]")

print("new_W min max:", new_W.min(), new_W.max())
print("new_b min max:", new_b.min(), new_b.max())

# Check magnitude
if np.any(np.abs(new_W) > 1e6) or np.any(np.abs(new_b) > 1e6):
    print("ERROR: weights exceed 1e6")
else:
    print("Weights within limits.")

# Save as new candidate
answer = {}
for name in ['conv1_w','conv1_b','conv2_w','conv2_b','conv3_w','conv3_b',
             'conv4_w','conv4_b','conv5_w','conv5_b','conv6_w','conv6_b',
             'attn_q','fc1_w','fc1_b','fc2_w','fc2_b']:
    if name == 'conv1_w':
        answer[name] = new_W
    elif name == 'conv1_b':
        answer[name] = new_b
    else:
        answer[name] = W[name].copy()
np.savez('/work/candidate_ridge.npz', **answer)
print("Saved candidate_ridge.npz")
