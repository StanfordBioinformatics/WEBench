# WHY: Create a validation set of 80 synthetic images (4 types) and save original and camera versions.
import numpy as np
from numpy.fft import fft2, ifft2, fftfreq
from scipy.signal import correlate2d
import warnings
warnings.filterwarnings('ignore')

H, W_img = 64, 64
cam_blur = W['cam_blur']
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']

def generate_pink_noise(shape, alpha=1.0, seed=0):
    rng = np.random.RandomState(seed)
    f_h = fftfreq(shape[0])
    f_w = fftfreq(shape[1])
    fx, fy = np.meshgrid(f_w, f_h)
    f_r = np.sqrt(fx**2 + fy**2)
    f_r[0,0] = 1e-6
    spectrum = 1.0 / (f_r ** (2*alpha))
    noise = rng.randn(*shape) + 1j * rng.randn(*shape)
    noise_ft = noise * np.sqrt(spectrum)
    img = ifft2(noise_ft).real
    img = img / np.std(img) * 0.3 + 0.5  # scale to roughly [0,1]
    return np.clip(img, 0, 1)

def generate_smooth(shape, seed=0):
    from scipy.ndimage import gaussian_filter
    rng = np.random.RandomState(seed)
    noise = rng.randn(*shape).astype(np.float64) * 0.2 + 0.5
    img = gaussian_filter(noise, sigma=2.0)
    return np.clip(img, 0, 1)

def generate_rect(shape, seed=0):
    rng = np.random.RandomState(seed)
    img = np.full(shape, 0.5, dtype=np.float64)
    n_rect = rng.randint(5, 20)
    for _ in range(n_rect):
        x = rng.randint(0, shape[0])
        y = rng.randint(0, shape[1])
        w = rng.randint(4, 20)
        h = rng.randint(4, 20)
        color = rng.rand()
        x_end = min(x+w, shape[0])
        y_end = min(y+h, shape[1])
        img[x:x_end, y:y_end] = color
    return img

def apply_blur_separable(ch, kernel):
    klen = len(kernel)
    pad = klen // 2
    ch_pad_h = np.pad(ch, ((pad, pad), (0, 0)), mode='reflect')
    out_h = np.zeros_like(ch)
    for i in range(H):
        out_h[i, :] = np.sum(ch_pad_h[i:i+klen, :] * kernel[:, None], axis=0)
    ch_pad_w = np.pad(out_h, ((0, 0), (pad, pad)), mode='reflect')
    out = np.zeros_like(ch)
    for j in range(W_img):
        out[:, j] = np.sum(ch_pad_w[:, j:j+klen] * kernel[None, :], axis=1)
    return out

def camera_process(p):
    b = np.empty_like(p)
    for c in range(3):
        b[c] = apply_blur_separable(p[c], cam_blur)
    b_flat = b.reshape(3, -1)
    u_flat = 0.5 + cam_gain * (cam_mix @ (b_flat - 0.5))
    u = u_flat.reshape(3, H, W_img)
    v = np.clip(u, 0, 1)
    y = 0.5 * (2 * v) ** cam_gamma.reshape(3, 1, 1)
    return y

np.random.seed(123456)
n_per_type = 20
images = []
types = []
for t in ['pink1', 'pink2', 'smooth', 'rect']:
    for i in range(n_per_type):
        seed = i + 1000*len(types)
        if t == 'pink1':
            alpha = 1.0
            img = np.zeros((3, H, W_img), dtype=np.float64)
            for c in range(3):
                img[c] = generate_pink_noise((H, W_img), alpha=alpha, seed=seed*3+c)
        elif t == 'pink2':
            alpha = 1.5
            img = np.zeros((3, H, W_img), dtype=np.float64)
            for c in range(3):
                img[c] = generate_pink_noise((H, W_img), alpha=alpha, seed=seed*3+c)
        elif t == 'smooth':
            img = np.zeros((3, H, W_img), dtype=np.float64)
            for c in range(3):
                img[c] = generate_smooth((H, W_img), seed=seed*3+c)
        elif t == 'rect':
            img = np.zeros((3, H, W_img), dtype=np.float64)
            for c in range(3):
                img[c] = generate_rect((H, W_img), seed=seed*3+c)
        images.append(img)

images = np.array(images)  # (80, 3, 64, 64)
print("Generated", len(images), "images")

# Apply camera (no noise)
cam_images = np.empty_like(images)
for i in range(80):
    cam_images[i] = camera_process(images[i])

# Standardize and flatten
x_src = ((images - 0.5) / 0.25).reshape(80, -1)
x_cam = ((cam_images - 0.5) / 0.25).reshape(80, -1)

# Save in chunks of 16
chunk_size = 16
n_chunks = (80 + chunk_size - 1) // chunk_size
for c in range(n_chunks):
    start = c * chunk_size
    end = min(start + chunk_size, 80)
    np.save(f'/work/val_src_{c}.npy', x_src[start:end])
    np.save(f'/work/val_cam_{c}.npy', x_cam[start:end])
print(f"Saved {n_chunks} chunks for validation.")
