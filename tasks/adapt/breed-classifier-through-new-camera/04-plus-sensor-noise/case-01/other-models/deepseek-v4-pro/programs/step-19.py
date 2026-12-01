# WHY: Generate images with more natural statistics (blurred noise) and test source predictions on original, no-blur camera, full camera.
import numpy as np

cam_blur = W['cam_blur']
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']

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

# Generate "natural-like" images: smooth random fields
np.random.seed(1234)
n = 16
# Start with white noise
noise = np.random.randn(n, 3, 64, 64).astype(np.float64) * 0.15 + 0.5
# Apply a mild blur to make it smooth
smooth_kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1])  # 5-tap blur
photos = np.empty_like(noise)
for i in range(n):
    for c in range(3):
        photos[i,c] = apply_blur(noise[i,c], smooth_kernel)
# Clip to [0,1]
photos = np.clip(photos, 0, 1)

# Full camera
cam_full = np.empty_like(photos)
for i in range(n):
    # blur
    b = np.empty_like(photos[i])
    for c in range(3):
        b[c] = apply_blur(photos[i,c], cam_blur)
    # color mix and gain
    b_flat = b.reshape(3, -1)
    u_flat = 0.5 + cam_gain * (cam_mix @ (b_flat - 0.5))
    u = u_flat.reshape(3, 64, 64)
    v = np.clip(u, 0, 1)
    # gamma
    y = 0.5 * (2 * v) ** cam_gamma.reshape(3, 1, 1)
    cam_full[i] = y

# No-blur camera
cam_noblur = np.empty_like(photos)
for i in range(n):
    b = photos[i]  # no blur
    b_flat = b.reshape(3, -1)
    u_flat = 0.5 + cam_gain * (cam_mix @ (b_flat - 0.5))
    u = u_flat.reshape(3, 64, 64)
    v = np.clip(u, 0, 1)
    y = 0.5 * (2 * v) ** cam_gamma.reshape(3, 1, 1)
    cam_noblur[i] = y

# Standardize and flatten
def stdize(imgs):
    return ((imgs - 0.5) / 0.25).reshape(n, -1)

x_orig = stdize(photos)
x_full = stdize(cam_full)
x_noblur = stdize(cam_noblur)

np.save('/work/x_smooth_orig.npy', x_orig)
np.save('/work/x_smooth_full.npy', x_full)
np.save('/work/x_smooth_noblur.npy', x_noblur)

print("Saved smooth images.")
print("Photo 0 mean:", photos[0].mean(), "std:", photos[0].std())
print("Full cam 0 mean:", cam_full[0].mean(), "std:", cam_full[0].std())
