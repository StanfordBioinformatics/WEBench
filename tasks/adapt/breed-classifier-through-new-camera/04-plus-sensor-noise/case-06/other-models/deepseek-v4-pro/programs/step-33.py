# WHY: Generate 100 synthetic natural images and their camera versions (deterministic) for evaluation of candidates.
import numpy as np
from scipy.ndimage import convolve1d, gaussian_filter

np.random.seed(123)
n_images = 100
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
        mag = 1.0 / (freq**2 + 0.01)
        F = mag * np.exp(1j * phase)
        img = np.fft.ifft2(F).real
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        p_imgs[i, c] = img

cam_blur = W['cam_blur'].astype(np.float64)
cam_blur = cam_blur / cam_blur.sum()
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']
A = cam_gain * cam_mix

# Apply camera (deterministic)
def apply_camera(p_imgs):
    N, C, H, W = p_imgs.shape
    y = np.empty_like(p_imgs)
    for i in range(N):
        # Blur
        b = np.empty_like(p_imgs[i])
        for c in range(C):
            pad = 5
            p_pad = np.pad(p_imgs[i,c], pad, mode='reflect')
            temp = convolve1d(p_pad, cam_blur, axis=0, mode='constant')
            temp = convolve1d(temp, cam_blur, axis=1, mode='constant')
            b[c] = temp[pad:-pad, pad:-pad]
        # Color + gain
        b_centered = b - 0.5
        b_flat = b_centered.transpose(1,2,0).reshape(-1,3)
        u_flat = b_flat @ A.T + 0.5
        u = u_flat.reshape(H, W, 3).transpose(2,0,1)
        # Gamma
        for c in range(C):
            y[i,c] = 0.5 * (2.0 * u[c]) ** cam_gamma[c]
    return y

y_imgs = apply_camera(p_imgs)

# Standardize
x_orig = (p_imgs - 0.5) / 0.25
x_cam = (y_imgs - 0.5) / 0.25

# Save originals and camera separately
np.save('/work/eval_orig.npy', x_orig.reshape(n_images, -1))
np.save('/work/eval_cam.npy', x_cam.reshape(n_images, -1))
print("Saved eval_orig.npy and eval_cam.npy")
