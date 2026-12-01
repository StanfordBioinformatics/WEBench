# WHY: Generate 128 synthetic images with 1/f^2 spectrum, and their camera versions with a fixed noise draw,
# for measuring logit statistics and evaluating candidates.
import numpy as np
from scipy.ndimage import convolve1d

np.random.seed(42)
n_images = 128
size = 64
channels = 3
p_imgs = np.empty((n_images, channels, size, size), dtype=np.float64)
for i in range(n_images):
    for c in range(channels):
        phase = np.random.rand(size, size) * 2 * np.pi
        fy = np.fft.fftfreq(size).reshape(-1, 1)
        fx = np.fft.fftfreq(size).reshape(1, -1)
        freq = np.sqrt(fx**2 + fy**2)
        freq[0,0] = 1.0
        mag = 1.0 / (freq**2 + 0.02)  # 1/f^2
        F = mag * np.exp(1j * phase)
        img = np.fft.ifft2(F).real
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        p_imgs[i, c] = img

# Camera parameters
cam_blur = W['cam_blur'].astype(np.float64) / W['cam_blur'].sum()
h = cam_blur
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']
A_mat = cam_gain * cam_mix
noise0 = W['cam_noise'][0]
noise1 = W['cam_noise'][1]

# Fixed noise draw for camera (to simulate hidden test's fixed draw)
np.random.seed(999)
noise_draw = np.random.randn(n_images, channels, size, size)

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

y_imgs = apply_camera_full(p_imgs, noise_draw)

# Standardize
x_orig = (p_imgs - 0.5) / 0.25
x_cam = (y_imgs - 0.5) / 0.25

# Save in batches of 16
batch_size = 16
for start in range(0, n_images, batch_size):
    end = min(start + batch_size, n_images)
    np.save(f'/work/ds_orig_{start}_{end-1}.npy', x_orig[start:end].reshape(end-start, -1))
    np.save(f'/work/ds_cam_{start}_{end-1}.npy', x_cam[start:end].reshape(end-start, -1))
    if start == 0:
        print(f"Saved batch 0..{end-1}")
print("All dataset saved.")
