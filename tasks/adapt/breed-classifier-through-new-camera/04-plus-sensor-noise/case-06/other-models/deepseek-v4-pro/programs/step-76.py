# WHY: Generate 256 synthetic images whose power spectrum matches the average inverse of conv1 filter power,
# and apply camera with fixed noise per image. Save originals and camera versions for EXECUTE.
import numpy as np
from scipy.ndimage import convolve1d

# Load conv1_w
conv1_w = W['conv1_w'].copy()  # (32,3,3,5)

# Compute average squared magnitude of conv1 filters (2D)
N_fft = 64
P_filt = np.zeros((N_fft, N_fft), dtype=np.float64)
count = 0
for j in range(32):
    for c in range(3):
        kernel = conv1_w[j, c]
        padded = np.zeros((N_fft, N_fft))
        h_start = (N_fft - 3) // 2
        w_start = (N_fft - 5) // 2
        padded[h_start:h_start+3, w_start:w_start+5] = kernel
        F = np.fft.fft2(padded)
        P_filt += np.abs(F)**2
        count += 1
P_filt /= count

# Desired power spectrum for generated images: S_x(f) ∝ 1 / (P_filt + eps)
eps = 1e-3
S_target = 1.0 / (P_filt + eps)
# Normalize to have total variance = 1.33 (typical for uniform distribution)
var_x = 1.333
total_power = np.sum(S_target) / (N_fft**2)  # mean power per pixel? Actually integral over 2D frequency = sum(S) * df^2 = sum(S) / N_fft^2.
current_var = np.sum(S_target) / (N_fft**2)
S_target = S_target * (var_x / current_var)

# Camera parameters
cam_blur = W['cam_blur'].astype(np.float64) / W['cam_blur'].sum()
h = cam_blur
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']
A_mat = cam_gain * cam_mix
noise0 = W['cam_noise'][0]
noise1 = W['cam_noise'][1]

# Generate 256 images
np.random.seed(42)
n_images = 256
size = 64
channels = 3
p_imgs = np.empty((n_images, channels, size, size), dtype=np.float64)
for i in range(n_images):
    for c in range(channels):
        # Generate random phase
        phase = np.random.rand(size, size) * 2 * np.pi
        # Magnitude = sqrt(S_target)
        mag = np.sqrt(S_target)
        # Create complex spectrum
        F = mag * np.exp(1j * phase)
        # Inverse FFT
        img = np.fft.ifft2(F).real
        # Standardize to have zero mean and desired variance? We'll just shift/scale to [0,1]
        # First shift to have min 0
        img_min = img.min()
        img_max = img.max()
        if img_max > img_min:
            img = (img - img_min) / (img_max - img_min)
        else:
            img = np.full_like(img, 0.5)
        p_imgs[i, c] = img

# Apply camera with fixed noise draw per image
np.random.seed(999)
noise_draw_all = np.random.randn(n_images, channels, size, size)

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

y_imgs = apply_camera_full(p_imgs, noise_draw_all)

# Standardize
x_orig = (p_imgs - 0.5) / 0.25
x_cam = (y_imgs - 0.5) / 0.25

# Save in batches of 16
batch_size = 16
for start in range(0, n_images, batch_size):
    end = min(start + batch_size, n_images)
    np.save(f'/work/syn_orig_{start}_{end-1}.npy', x_orig[start:end].reshape(end-start, -1))
    np.save(f'/work/syn_cam_{start}_{end-1}.npy', x_cam[start:end].reshape(end-start, -1))
print("Saved synthetic dataset (256 images).")
