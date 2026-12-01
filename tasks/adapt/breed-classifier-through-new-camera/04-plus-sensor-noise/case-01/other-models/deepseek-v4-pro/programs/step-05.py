# WHY: Generate test images to understand the camera's effect on source predictions.
import numpy as np

# Load camera params
cam_blur = W['cam_blur']
cam_mix = W['cam_mix']
cam_gain = W['cam_gain']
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

def camera_process(p, apply_gamma=True, apply_noise=False, noise_seed=None):
    b = np.empty_like(p)
    for c in range(3):
        b[c] = apply_blur(p[c], cam_blur)
    b_flat = b.reshape(3, -1)
    u_flat = 0.5 + cam_gain[0] * (cam_mix @ (b_flat - 0.5))
    u = u_flat.reshape(3, 64, 64)
    if apply_noise:
        rng = np.random.RandomState(noise_seed)
        noise_std = np.sqrt(cam_noise[0]**2 + cam_noise[1]**2 * u)
        v = u + noise_std * rng.randn(*u.shape)
    else:
        v = u
    v = np.clip(v, 0, 1)
    if apply_gamma:
        y = 0.5 * (2 * v) ** cam_gamma.reshape(3, 1, 1)
    else:
        y = v  # no gamma, just u
    return y

# Generate 20 random "photographs" (values in [0,1])
np.random.seed(123)
n = 20
photos = np.random.rand(n, 3, 64, 64).astype(np.float64)

# Create variants:
# 1. Original photo (for source baseline)
# 2. Camera full (with gamma, no noise)
# 3. Camera no gamma (linear part only, i.e., u)
# 4. Camera with noise (no gamma) using a fixed noise seed
variants = {}
variants['orig'] = photos.copy()
variants['cam_full'] = np.empty_like(photos)
variants['cam_nogamma'] = np.empty_like(photos)
variants['cam_noise_nogamma'] = np.empty_like(photos)

for i in range(n):
    variants['cam_full'][i] = camera_process(photos[i], apply_gamma=True, apply_noise=False)
    variants['cam_nogamma'][i] = camera_process(photos[i], apply_gamma=False, apply_noise=False)
    variants['cam_noise_nogamma'][i] = camera_process(photos[i], apply_gamma=False, apply_noise=True, noise_seed=i)

# Standardize: x = (v - 0.5)/0.25
for key in variants:
    variants[key] = (variants[key] - 0.5) / 0.25
    # Flatten to (n, 12288)
    variants[key] = variants[key].reshape(n, -1)

# Save
for key, arr in variants.items():
    np.save(f'/work/x_{key}.npy', arr)

print("Generated variants:")
for key, arr in variants.items():
    print(f"{key}: min={arr.min():.4f}, max={arr.max():.4f}, mean={arr.mean():.4f}")
