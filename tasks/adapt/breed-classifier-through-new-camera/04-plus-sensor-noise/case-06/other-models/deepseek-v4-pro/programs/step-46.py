# WHY: Directly optimize new conv1 weights via least squares on patches from synthetic images,
# predicting original conv1 pre-activation from a 3x5 patch of camera image.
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

# Generate synthetic images (30 images, 64x64)
np.random.seed(1234)
n_img = 30
size = 64
channels = 3
p_imgs = np.empty((n_img, channels, size, size), dtype=np.float64)
for i in range(n_img):
    for c in range(channels):
        # Use 1/f^2 spectrum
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

# Apply camera with noise (random noise per pixel per image)
def apply_camera_full(p_imgs, noise_draw=None):
    N, C, H, W = p_imgs.shape
    if noise_draw is None:
        noise_draw = np.random.randn(N, C, H, W)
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

# Extract patches: for each position (i,j) in the image (with valid borders for 3x5),
# we get a patch of x_y and the corresponding scalar target for each conv1 output channel.
# The original conv1 has kernel 3x5, applied with stride 2, but we can use all positions
# for training (dense). We'll collect patches from all images, subsample to avoid huge memory.
# We'll take every 2nd pixel in both spatial dims, and from each image we'll use a subset.
patch_radius_h = 1  # kernel height 3 -> half = 1
patch_radius_w = 2  # kernel width 5 -> half = 2

X_patches = []  # will hold flattened x_y patches (45 elements)
Y_targets = [[] for _ in range(32)]  # each list for one output channel

for i in range(n_img):
    # For each valid position
    for hh in range(patch_radius_h, size - patch_radius_h, 2):  # stride 2
        for ww in range(patch_radius_w, size - patch_radius_w, 2):
            # Extract patch from x_y: shape (3, 3, 5)
            patch_y = x_y[i, :, hh-1:hh+2, ww-2:ww+3]  # 3 channels, 3 rows, 5 cols
            # Target for each channel: original conv1 response on x_p at this position
            # The original conv1 uses the same patch location relative to the output position.
            patch_p = x_p[i, :, hh-1:hh+2, ww-2:ww+3]
            # Compute pre-activation for each output channel j
            # z_j = sum_{c,u,v} W_orig[j,c,u,v] * patch_p[c,u,v]
            # We can compute all at once using tensordot.
            # But we'll do in a loop for clarity, or vectorized.
            # W_orig shape (32,3,3,5)
            # patch_p shape (3,3,5)
            z = np.tensordot(W_orig, patch_p, axes=([1,2,3], [0,1,2]))  # shape (32,)
            X_patches.append(patch_y.flatten())
            for j in range(32):
                Y_targets[j].append(z[j])

X = np.array(X_patches)  # (N_patches, 45)
print("Number of patches:", X.shape[0])

# For each output channel, solve least squares: Y_j = X @ w_j + intercept
new_W = np.zeros((32, 3, 3, 5), dtype=np.float64)
new_b = np.zeros(32, dtype=np.float64)

# Add a column of ones for intercept
X_aug = np.hstack([X, np.ones((X.shape[0], 1))])

for j in range(32):
    y_j = np.array(Y_targets[j])
    coeff, _, _, _ = np.linalg.lstsq(X_aug, y_j, rcond=None)
    w_j = coeff[:45]
    intercept = coeff[45]
    new_W[j] = w_j.reshape(3, 3, 5)
    new_b[j] = intercept  # This replaces the original bias entirely
    if j % 8 == 0:
        print(f"  Channel {j}: MSE residual = {np.mean((X_aug @ coeff - y_j)**2):.6f}")

print("new_W min max:", new_W.min(), new_W.max())
print("new_b min max:", new_b.min(), new_b.max())

# Save candidate11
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
np.savez('/work/candidate11.npz', **answer)
print("Saved candidate11.npz")
