# WHY: Generate 16 random images and their camera versions (no noise) to evaluate source network agreement.
import numpy as np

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
        y = v
    return y

# Generate 16 random photos from [0,1]
np.random.seed(42)
n = 16
photos = np.random.rand(n, 3, 64, 64).astype(np.float64)

# Camera images with zero noise, with gamma
cam_images = np.empty_like(photos)
for i in range(n):
    cam_images[i] = camera_process(photos[i], apply_gamma=True, apply_noise=False)

# Standardise
x_src = (photos - 0.5) / 0.25
x_cam = (cam_images - 0.5) / 0.25

# Flatten
x_src_flat = x_src.reshape(n, -1)
x_cam_flat = x_cam.reshape(n, -1)

# Save
np.save('/work/x_src_16.npy', x_src_flat)
np.save('/work/x_cam_16.npy', x_cam_flat)

print("Saved 16 original and camera images.")
print("Source logits on original will be compared with source logits on camera.")
