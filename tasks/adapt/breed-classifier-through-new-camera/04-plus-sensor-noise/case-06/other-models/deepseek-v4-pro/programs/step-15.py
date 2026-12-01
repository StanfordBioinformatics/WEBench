# WHY: Generate 16 synthetic "natural" images (random phase, 1/f magnitude) and their camera versions,
# to evaluate source network's baseline agreement on more realistic data.
import numpy as np
from scipy.ndimage import convolve1d

def generate_natural_image(size=64, channels=3, alpha=1.0):
    # Generate an image with 1/f^alpha power spectrum
    img = np.zeros((channels, size, size), dtype=np.float64)
    for c in range(channels):
        # Random phase
        phase = np.random.rand(size, size) * 2 * np.pi
        # Magnitude: 1/f^alpha, with f=0 at center
        fy = np.fft.fftfreq(size).reshape(-1, 1)
        fx = np.fft.fftfreq(size).reshape(1, -1)
        freq = np.sqrt(fx**2 + fy**2)
        freq[0,0] = 1.0  # avoid division by zero
        mag = 1.0 / (freq ** alpha + 1e-6)
        # Create Fourier transform
        F = mag * np.exp(1j * phase)
        # Inverse FFT
        img_c = np.fft.ifft2(F).real
        # Normalize to [0,1] using min-max
        img_c = (img_c - img_c.min()) / (img_c.max() - img_c.min() + 1e-8)
        img[c] = img_c
    return img

np.random.seed(123)
n_images = 16
p_imgs = np.array([generate_natural_image(alpha=1.0) for _ in range(n_images)])

# Apply camera (deterministic) to get y
cam_blur = W['cam_blur'].astype(np.float64)
cam_blur = cam_blur / cam_blur.sum()
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']
A = cam_gain * cam_mix

def apply_camera(p_imgs):
    N, C, H, W = p_imgs.shape
    # Blur
    b = np.empty_like(p_imgs)
    for i in range(N):
        for c in range(C):
            pad = 5
            p_pad = np.pad(p_imgs[i,c], pad, mode='reflect')
            temp = convolve1d(p_pad, cam_blur, axis=0, mode='constant')
            temp = convolve1d(temp, cam_blur, axis=1, mode='constant')
            b[i,c] = temp[pad:-pad, pad:-pad]
    # Color mix + gain
    b_centered = b - 0.5
    b_flat = b_centered.transpose(0,2,3,1).reshape(-1,3)
    u_flat = b_flat @ A.T + 0.5
    u = u_flat.reshape(N, H, W, 3).transpose(0,3,1,2)
    # Gamma
    y = np.empty_like(u)
    for c in range(C):
        y[:,c] = 0.5 * (2.0 * u[:,c]) ** cam_gamma[c]
    return y

y_imgs = apply_camera(p_imgs)

# Standardize
x_orig = (p_imgs - 0.5) / 0.25
x_cam = (y_imgs - 0.5) / 0.25

# Combine: first original, then camera
x_all = np.concatenate([x_orig.reshape(n_images, -1), x_cam.reshape(n_images, -1)], axis=0)
np.save('/work/nat_test.npy', x_all)
print("Saved nat_test.npy", x_all.shape)
