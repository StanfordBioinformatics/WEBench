# WHY: Generate 64 synthetic images with varied statistics to measure camera effect on source logits.
import numpy as np
from scipy.ndimage import convolve1d, gaussian_filter

def generate_image(seed):
    np.random.seed(seed)
    # Base: white noise with 1/f^alpha spectrum
    alpha = np.random.uniform(0.8, 1.5)
    img = np.random.randn(3, 64, 64)
    freqs_y = np.fft.fftfreq(64, d=1).reshape(64,1)
    freqs_x = np.fft.fftfreq(64, d=1).reshape(1,64)
    freq_mag = np.sqrt(freqs_y**2 + freqs_x**2)
    freq_mag[0,0] = 1e-6
    filt = 1.0 / (freq_mag**alpha + 0.05)
    for c in range(3):
        fft = np.fft.fft2(img[c])
        fft_filtered = fft * np.fft.ifftshift(filt)
        img[c] = np.fft.ifft2(fft_filtered).real
    # Normalize to [0,1] with random contrast
    for c in range(3):
        img[c] -= img[c].min()
        img[c] /= img[c].max()
    # Random color tint
    tint = np.random.rand(3,1,1) * 0.6 + 0.4
    img = img * tint
    # Add some low-frequency variation
    low_freq = np.zeros_like(img)
    for c in range(3):
        low = gaussian_filter(np.random.randn(64,64), sigma=5.0)
        low = (low - low.min()) / (low.max() - low.min()) * 0.3
        low_freq[c] = low
    img = np.clip(img + low_freq, 0, 1)
    return img.astype(np.float64)

images = [generate_image(i) for i in range(64)]
p_batch = np.array(images)
np.save('/work/measure_p.npy', p_batch)
print("Saved measure_p.npy with shape", p_batch.shape)

# Generate camera versions with zero noise
cam_blur = W['cam_blur']
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']
cam_noise = W['cam_noise']

def apply_camera(p, noise=None):
    b = np.zeros_like(p)
    for c in range(3):
        temp = convolve1d(p[c], cam_blur, axis=0, mode='reflect')
        b[c] = convolve1d(temp, cam_blur, axis=1, mode='reflect')
    A = cam_gain * cam_mix
    b_flat = b.reshape(3, -1)
    u_flat = 0.5 + A @ (b_flat - 0.5)
    u = u_flat.reshape(3, 64, 64)
    if noise is None:
        noise = np.zeros_like(u)
    v = np.clip(u + noise * np.sqrt(cam_noise[0]**2 + cam_noise[1]**2 * u), 0, 1)
    y = 0.5 * (2 * v) ** cam_gamma.reshape(3,1,1)
    return y

y_batch_zero = np.array([apply_camera(p, noise=np.zeros((3,64,64))) for p in p_batch])
np.save('/work/measure_y0.npy', y_batch_zero)
print("Saved measure_y0.npy with shape", y_batch_zero.shape)

# Also generate with random noise (different seed per image)
y_batch_noisy = np.array([apply_camera(p, noise=np.random.randn(3,64,64)) for p in p_batch])
np.save('/work/measure_yn.npy', y_batch_noisy)
print("Saved measure_yn.npy with shape", y_batch_noisy.shape)
