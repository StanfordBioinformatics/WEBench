# WHY: Generate 128 diverse images with wide range of statistics to fit a robust linear logit map.
import numpy as np
from scipy.ndimage import gaussian_filter, convolve1d

def generate_diverse_image(seed):
    np.random.seed(seed)
    # Randomly choose type: constant, gradient, noise, structured, etc.
    img_type = np.random.choice(['constant', 'ramp', 'noise', 'spots', 'mixed'])
    if img_type == 'constant':
        # Random constant color
        img = np.random.rand(3, 1, 1) * np.ones((3, 64, 64))
    elif img_type == 'ramp':
        # Random directional ramp
        angle = np.random.uniform(0, 2*np.pi)
        x = np.linspace(-1, 1, 64).reshape(1, 64)
        y = np.linspace(-1, 1, 64).reshape(64, 1)
        ramp = np.cos(angle)*x + np.sin(angle)*y
        ramp = (ramp - ramp.min()) / (ramp.max() - ramp.min() + 1e-8)
        base = np.random.rand(3, 1, 1) * 0.5 + 0.25
        img = base * ramp.reshape(1, 64, 64) + np.random.rand(3,1,1)*0.2
        img = np.clip(img, 0, 1)
    elif img_type == 'noise':
        # 1/f noise
        alpha = np.random.uniform(0.5, 2.0)
        img = np.random.randn(3, 64, 64)
        fy = np.fft.fftfreq(64).reshape(64, 1)
        fx = np.fft.fftfreq(64).reshape(1, 64)
        freq = np.sqrt(fy**2 + fx**2)
        freq[0,0] = 1e-6
        filt = 1.0 / (freq**alpha + 0.1)
        for c in range(3):
            fft = np.fft.fft2(img[c])
            fft_f = fft * np.fft.ifftshift(filt)
            img[c] = np.fft.ifft2(fft_f).real
        # Normalize to [0,1] with random contrast
        for c in range(3):
            img[c] = (img[c] - img[c].min()) / (img[c].max() - img[c].min() + 1e-8)
        # Random tint
        tint = np.random.rand(3, 1, 1) * 0.7 + 0.3
        img = img * tint
        img = np.clip(img, 0, 1)
    elif img_type == 'spots':
        # Random Gaussian blobs
        img = np.zeros((3, 64, 64))
        for _ in range(np.random.randint(5, 30)):
            x0 = np.random.randint(0, 64)
            y0 = np.random.randint(0, 64)
            amp = np.random.rand(3) * 2 - 0.5
            sigma = np.random.uniform(1, 10)
            y, x = np.mgrid[0:64, 0:64]
            g = np.exp(-((x-x0)**2 + (y-y0)**2) / (2*sigma**2))
            for c in range(3):
                img[c] += amp[c] * g
        img = np.clip(img, 0, 1)
    else:  # mixed
        # Combine low-frequency background with texture
        low = np.random.randn(3, 64, 64)
        for c in range(3):
            low[c] = gaussian_filter(low[c], sigma=8.0)
        low = (low - low.min()) / (low.max() - low.min() + 1e-8)
        # texture
        tex = np.random.randn(3, 64, 64)
        fy = np.fft.fftfreq(64).reshape(64, 1)
        fx = np.fft.fftfreq(64).reshape(1, 64)
        freq = np.sqrt(fy**2 + fx**2)
        freq[0,0] = 1e-6
        filt = 1.0 / (freq**1.2 + 0.2)
        for c in range(3):
            fft = np.fft.fft2(tex[c])
            fft_f = fft * np.fft.ifftshift(filt)
            tex[c] = np.fft.ifft2(fft_f).real
        tex = (tex - tex.min()) / (tex.max() - tex.min() + 1e-8)
        img = low * 0.6 + tex * 0.4
        img = np.clip(img, 0, 1)
    return img.astype(np.float64)

# Generate 128 images
images = [generate_diverse_image(i) for i in range(128)]
p_batch = np.array(images)
np.save('/work/big_p.npy', p_batch)
print("Saved big_p.npy with shape", p_batch.shape)

# Generate camera versions (zero noise)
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

y_zero = np.array([apply_camera(p, noise=np.zeros((3,64,64))) for p in p_batch])
np.save('/work/big_y0.npy', y_zero)
print("Saved big_y0.npy")

# Generate camera versions with random noise (one fixed seed per image, but we can just use random)
np.random.seed(999)
y_noisy = np.array([apply_camera(p, noise=np.random.randn(3,64,64)) for p in p_batch])
np.save('/work/big_yn.npy', y_noisy)
print("Saved big_yn.npy")
