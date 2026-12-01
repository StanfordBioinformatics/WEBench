# WHY: Correct candidate11: target y_j should be source_conv1_preact = conv1_w * x_p + conv1_b (not just conv1_w * x_p).
# Re-run regression with correct target.
import numpy as np
from scipy.ndimage import convolve1d, gaussian_filter

# Source conv1 weights
W_orig = W['conv1_w'].copy()  # (32,3,3,5)
b_orig = W['conv1_b'].copy()  # (32,)

# Camera parameters
cam_blur = W['cam_blur'].astype(np.float64)
cam_blur = cam_blur / cam_blur.sum()
h = cam_blur
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']
A_mat = cam_gain * cam_mix
noise0 = W['cam_noise'][0]
noise1 = W['cam_noise'][1]

# Generate synthetic images (50 images, 64x64)
np.random.seed(1234)
n_img = 50
size = 64
channels = 3
p_imgs = np.empty((n_img, channels, size, size), dtype=np.float64)
for i in range(n_img):
    for c in range(channels):
        phase = np.random.rand(size, size) * 2 * np.pi
        fy = np.fft.fftfreq(size).reshape(-1, 1)
        fx = np.fft.fftfreq(size).reshape(1, -1)
        freq = np.sqrt(fx**2 + fy**2)
        freq[0,0] = 1.0
        mag = 1.0 / (freq**2 + 0.02)
        F = mag * np.exp(1j * phase)
        img = np.fft.ifft2(F).real
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        p_imgs[i, c] = img

# Apply camera with noise
def apply_camera_full(p_imgs, noise_draw):
    N, C, H, W = p_imgs.shape
    b = np.empty_like(p_imgs)
    for i in range(N):
        for c in range(C):
            pad = 5
            p_pad = np.pad(p_imgs[i,c], pad, mode='reflect')
            temp = convolve1d(p_pad, h, axis=0, mode='constant')
            temp = convolve1d(temp, h, axis=1, mode='constant')
            b[i,c] = temp[pad:-pad, pad:-pad]
    b_centered = b - 0.5
    b_flat = b_centered.transpose(0,2,3,1).reshape(-1,3)
    u_flat = b_flat @ A_mat.T + 0.5
    u = u_flat.reshape(N, H, W, 3).transpose(0,3,1,2)
    noise_std = np.sqrt(noise0**2 + noise1**2 * u)
    v = np.clip(u + noise_draw * noise_std, 0.0, 1.0)
    y = np.empty_like(v)
    for c in range(C):
        y[:,c] = 0.5 * (2.0 * v[:,c]) ** cam_gamma[c]
    return y

np.random.seed(9999)
noise_draw = np.random.randn(n_img, channels, size, size)
y_imgs = apply_camera_full(p_imgs, noise_draw)

# Standardize
x_p = 4.0 * p_imgs - 2.0
x_y = 4.0 * y_imgs - 2.0

# Extract patches at stride 2 (valid positions for conv1 output)
patch_radius_h = 1
patch_radius_w = 2
X_patches = []
Y_targets = [[] for _ in range(32)]

for i in range(n_img):
    for hh in range(patch_radius_h, size - patch_radius_h, 2):
        for ww in range(patch_radius_w, size - patch_radius_w, 2):
            patch_y = x_y[i, :, hh-1:hh+2, ww-2:ww+3]  # (3,3,5)
            patch_p = x_p[i, :, hh-1:hh+2, ww-2:ww+3]
            # Target: source conv1 pre-activation (before ReLU)
            z = np.tensordot(W_orig, patch_p, axes=([1,2,3],[0,1,2])) + b_orig  # (32,)
            X_patches.append(patch_y.flatten())
            for j in range(32):
                Y_targets[j].append(z[j])

X = np.array(X_patches)  # (N, 45)
print("Number of patches:", X.shape[0])

# Solve per channel
new_W = np.zeros((32, 3, 3, 5), dtype=np.float64)
new_b = np.zeros(32, dtype=np.float64)
X_aug = np.hstack([X, np.ones((X.shape[0], 1))])

for j in range(32):
    y_j = np.array(Y_targets[j])
    coeff, _, _, _ = np.linalg.lstsq(X_aug, y_j, rcond=None)
    w_j = coeff[:45]
    intercept = coeff[45]
    new_W[j] = w_j.reshape(3, 3, 5)
    new_b[j] = intercept  # This is the new bias (since target includes old bias)
    if j % 8 == 0:
        mse = np.mean((X_aug @ coeff - y_j)**2)
        print(f"  Channel {j}: MSE={mse:.4f}, intercept={intercept:.4f} (old bias={b_orig[j]:.4f})")

print("new_W min max:", new_W.min(), new_W.max())
print("new_b min max:", new_b.min(), new_b.max())

# Save candidate12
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
np.savez('/work/candidate12.npz', **answer)
print("Saved candidate12.npz")
