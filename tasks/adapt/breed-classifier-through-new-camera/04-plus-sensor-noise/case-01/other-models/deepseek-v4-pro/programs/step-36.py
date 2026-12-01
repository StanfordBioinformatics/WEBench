# WHY: Generate a diverse calibration set of 200 random images for logit correction.
import numpy as np

cam_blur = W['cam_blur']
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']
cam_noise = W['cam_noise']

def apply_blur(ch, kernel):
    klen = len(kernel)
    pad = klen // 2
    ch_pad_h = np.pad(ch, ((pad, pad), (0, 0)), mode='reflect')
    H, W = ch.shape
    out_h = np.zeros_like(ch)
    for i in range(H):
        out_h[i, :] = np.sum(ch_pad_h[i:i+klen, :] * kernel[:, None], axis=0)
    out_h_pad_w = np.pad(out_h, ((0, 0), (pad, pad)), mode='reflect')
    out = np.zeros_like(ch)
    for j in range(W):
        out[:, j] = np.sum(out_h_pad_w[:, j:j+klen] * kernel[None, :], axis=1)
    return out

def camera_process(p, noise=None):
    b = np.empty_like(p)
    for c in range(3):
        b[c] = apply_blur(p[c], cam_blur)
    b_flat = b.reshape(3, -1)
    u_flat = 0.5 + cam_gain * (cam_mix @ (b_flat - 0.5))
    u = u_flat.reshape(3, 64, 64)
    if noise is None:
        v = u
    else:
        noise_std = np.sqrt(cam_noise[0]**2 + cam_noise[1]**2 * u)
        v = u + noise_std * noise
    v = np.clip(v, 0, 1)
    y = 0.5 * (2 * v) ** cam_gamma.reshape(3, 1, 1)
    return y

def generate_pink_noise(shape, alpha=1.0):
    # Generate 1/f^alpha noise in frequency domain
    H, W = shape
    f_h = np.fft.fftfreq(H)
    f_w = np.fft.fftfreq(W)
    f_h, f_w = np.meshgrid(f_w, f_h)  # careful: shape (H,W)
    f_r = np.sqrt(f_h**2 + f_w**2)
    f_r[0,0] = 1e-6
    noise = np.random.randn(H, W)
    ft = np.fft.fft2(noise)
    ft_filtered = ft * (1 / (f_r ** alpha))
    img = np.fft.ifft2(ft_filtered).real
    return img

# Generate 4 types, 50 each = 200 images
np.random.seed(12345)
n_per_type = 50
types = ['uniform', 'smooth', 'pink', 'rect']
images = []

for t in types:
    for i in range(n_per_type):
        if t == 'uniform':
            p = np.random.rand(3, 64, 64).astype(np.float64)
        elif t == 'smooth':
            # white noise blurred with Gaussian 3x3
            from scipy.ndimage import gaussian_filter
            noise = np.random.randn(3, 64, 64).astype(np.float64) * 0.2 + 0.5
            p = gaussian_filter(noise, sigma=(0, 2, 2))  # blur each channel
            p = np.clip(p, 0, 1)
        elif t == 'pink':
            p = np.empty((3, 64, 64), dtype=np.float64)
            for c in range(3):
                pink = generate_pink_noise((64, 64), alpha=1.0)
                # normalize to [0,1]
                pink = (pink - pink.min()) / (pink.max() - pink.min())
                p[c] = pink
        elif t == 'rect':
            # random colored rectangles on gray background
            p = np.full((3, 64, 64), 0.5, dtype=np.float64)
            n_rect = np.random.randint(5, 20)
            for _ in range(n_rect):
                x = np.random.randint(0, 64)
                y = np.random.randint(0, 64)
                w = np.random.randint(4, 20)
                h = np.random.randint(4, 20)
                color = np.random.rand(3)
                x_end = min(x+w, 64)
                y_end = min(y+h, 64)
                p[:, x:x_end, y:y_end] = color.reshape(3,1,1)
        images.append(p)

images = np.array(images)  # (200, 3, 64, 64)
print("Generated images shape:", images.shape)

# Apply camera with noise (fixed noise per image)
np.random.seed(67890)
cam_images = np.empty_like(images)
for i in range(200):
    noise = np.random.randn(3, 64, 64).astype(np.float64)
    cam_images[i] = camera_process(images[i], noise=noise)

# Standardize
x_src = (images - 0.5) / 0.25
x_cam = (cam_images - 0.5) / 0.25

# Flatten
x_src_flat = x_src.reshape(200, -1)
x_cam_flat = x_cam.reshape(200, -1)

# Save in chunks of 16 for EXECUTE
chunk_size = 16
n_chunks = (200 + chunk_size - 1) // chunk_size
for c in range(n_chunks):
    start = c * chunk_size
    end = min(start + chunk_size, 200)
    np.save(f'/work/cal_src_{c}.npy', x_src_flat[start:end])
    np.save(f'/work/cal_cam_{c}.npy', x_cam_flat[start:end])

print(f"Saved {n_chunks} chunks for calibration.")
