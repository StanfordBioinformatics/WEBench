# WHY: Test the camera transformation and its effect on the source network's predictions.
# We'll generate a few random photos, apply the camera (zero noise), and compare source logits.
import numpy as np

cam_blur = W['cam_blur']
cam_mix = W['cam_mix']
cam_gain = W['cam_gain']
cam_gamma = W['cam_gamma']
cam_noise = W['cam_noise']

def apply_blur(ch, kernel):
    # ch: (H,W), kernel: 1D symmetric
    klen = len(kernel)
    pad = klen // 2
    # along height
    ch_pad_h = np.pad(ch, ((pad, pad), (0, 0)), mode='reflect')
    H, W = ch.shape
    out_h = np.zeros_like(ch)
    for i in range(H):
        out_h[i, :] = np.sum(ch_pad_h[i:i+klen, :] * kernel[:, None], axis=0)
    # along width
    out_h_pad_w = np.pad(out_h, ((0, 0), (pad, pad)), mode='reflect')
    out = np.zeros_like(ch)
    for j in range(W):
        out[:, j] = np.sum(out_h_pad_w[:, j:j+klen] * kernel[None, :], axis=1)
    return out

def camera_process(p, noise=None):
    # p: [3,64,64] in [0,1]
    b = np.empty_like(p)
    for c in range(3):
        b[c] = apply_blur(p[c], cam_blur)
    # color mix and gain
    b_flat = b.reshape(3, -1)  # (3, 4096)
    u_flat = 0.5 + cam_gain[0] * (cam_mix @ (b_flat - 0.5))
    u = u_flat.reshape(3, 64, 64)
    if noise is None:
        noise_std = 0.0
    else:
        noise_std = np.sqrt(cam_noise[0]**2 + cam_noise[1]**2 * u)
    v = u + noise_std * noise  # noise should be standard normal per pixel, but we'll pass noise array or scalar
    v = np.clip(v, 0, 1)
    # gamma
    y = 0.5 * (2 * v) ** cam_gamma.reshape(3, 1, 1)
    return y

# Generate 4 random photos
np.random.seed(42)
photos = np.random.rand(4, 3, 64, 64).astype(np.float64)

# Compute camera images with zero noise
cam_images = np.empty_like(photos)
for i in range(4):
    cam_images[i] = camera_process(photos[i], noise=0.0)

# Standardise: x = (v - 0.5)/0.25
x_src = (photos - 0.5) / 0.25
x_cam = (cam_images - 0.5) / 0.25

# Flatten to (n, 12288) for EXECUTE
x_src_flat = x_src.reshape(4, -1)
x_cam_flat = x_cam.reshape(4, -1)

# Save both sets
np.save('/work/x_src.npy', x_src_flat)
np.save('/work/x_cam.npy', x_cam_flat)

print("Saved 4 original and 4 camera images.")
print("Photo 0 channel 0 mean:", photos[0,0].mean())
print("Cam image 0 channel 0 mean:", cam_images[0,0].mean())
print("x_src 0 min/max:", x_src_flat[0].min(), x_src_flat[0].max())
print("x_cam 0 min/max:", x_cam_flat[0].min(), x_cam_flat[0].max())
