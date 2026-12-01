# WHY: Generate 256 images with naturalistic statistics for training a robust linear logit map.
import numpy as np
from scipy.ndimage import gaussian_filter

# Parameters for natural image model
# Color covariance: from typical natural images (after mean subtraction and scaling)
# We'll use a correlation matrix with high inter-channel correlation.
C_xp = np.array([[1.0, 0.95, 0.9],
                  [0.95, 1.0, 0.95],
                  [0.9, 0.95, 1.0]])
var_xp = 1.33  # variance of standardized natural images
L = np.linalg.cholesky(C_xp * var_xp)  # 3x3

# Spatial power spectrum: S(f) = 1 / (f^2 + f0^2)
N = 64
freqs_1d = np.fft.fftfreq(N)
fy, fx = np.meshgrid(freqs_1d, freqs_1d, indexing='ij')
f = np.sqrt(fy**2 + fx**2)
f0 = 0.04
S = 1.0 / (f**2 + f0**2)
S[0,0] = S[0,1]  # avoid inf
# Normalize so that sum(S)/N^2 = 1 (unit spatial variance)
S = S / (np.sum(S) / N**2)
sqrt_S = np.sqrt(S)

def generate_natural_image(seed):
    rng = np.random.RandomState(seed)
    # Generate 3-channel white noise
    x_p = rng.randn(3, N, N)
    for c in range(3):
        fft = np.fft.fft2(x_p[c])
        fft_filtered = fft * sqrt_S
        x_p[c] = np.fft.ifft2(fft_filtered).real
    # Apply color correlation
    x_p_flat = x_p.reshape(3, -1)
    x_p_flat = L @ x_p_flat
    x_p = x_p_flat.reshape(3, N, N)
    # Convert to [0,1] image: v = 0.5 + 0.25 * x_p, with clipping
    v = 0.5 + 0.25 * x_p
    # Add random brightness shift
    shift = rng.uniform(-0.1, 0.1)
    v = v + shift
    v = np.clip(v, 0, 1)
    return v.astype(np.float64)

# Generate 256 images
images = [generate_natural_image(i) for i in range(256)]
p_batch = np.array(images)
np.save('/work/nat_p.npy', p_batch)
print("Saved nat_p.npy shape:", p_batch.shape)

# Generate camera versions with zero noise and with random noise
cam_blur = W['cam_blur']
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']
cam_noise = W['cam_noise']

from scipy.ndimage import convolve1d

def apply_camera(p, noise_seed=None):
    b = np.zeros_like(p)
    for c in range(3):
        temp = convolve1d(p[c], cam_blur, axis=0, mode='reflect')
        b[c] = convolve1d(temp, cam_blur, axis=1, mode='reflect')
    A = cam_gain * cam_mix
    b_flat = b.reshape(3, -1)
    u_flat = 0.5 + A @ (b_flat - 0.5)
    u = u_flat.reshape(3, 64, 64)
    if noise_seed is not None:
        rng = np.random.RandomState(noise_seed)
        noise = rng.randn(3, 64, 64)
    else:
        noise = np.zeros_like(u)
    v = np.clip(u + noise * np.sqrt(cam_noise[0]**2 + cam_noise[1]**2 * u), 0, 1)
    y = 0.5 * (2 * v) ** cam_gamma.reshape(3,1,1)
    return y

y_zero = np.array([apply_camera(p) for p in p_batch])
np.save('/work/nat_y0.npy', y_zero)
print("Saved nat_y0.npy")

y_noisy = np.array([apply_camera(p, noise_seed=1000+i) for i, p in enumerate(p_batch)])
np.save('/work/nat_yn.npy', y_noisy)
print("Saved nat_yn.npy")

# Split into train (first 128) and val (last 128)
np.save('/work/train_p.npy', p_batch[:128])
np.save('/work/train_y0.npy', y_zero[:128])
np.save('/work/train_yn.npy', y_noisy[:128])
np.save('/work/val_p.npy', p_batch[128:])
np.save('/work/val_y0.npy', y_zero[128:])
np.save('/work/val_yn.npy', y_noisy[128:])
print("Saved train/val splits")
