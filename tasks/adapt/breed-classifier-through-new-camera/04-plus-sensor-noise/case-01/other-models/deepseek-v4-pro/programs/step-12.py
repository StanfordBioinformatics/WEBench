# WHY: Correct the previous block: W is preloaded, not from file. Also compute no-blur camera variant and test source network.
import numpy as np

# W is already a dict-like object in the sandbox. Let's verify.
print(type(W), list(W.keys())[:5])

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

def camera_process_noblur(p, apply_gamma=True):
    # No blur: directly use p as b
    b = p
    b_flat = b.reshape(3, -1)
    u_flat = 0.5 + cam_gain * (cam_mix @ (b_flat - 0.5))
    u = u_flat.reshape(3, 64, 64)
    v = u  # no noise, no clip? The clip might be needed but we ignore
    v = np.clip(v, 0, 1)
    if apply_gamma:
        y = 0.5 * (2 * v) ** cam_gamma.reshape(3, 1, 1)
    else:
        y = v
    return y

# Load the 16 photos we generated earlier
photos_16 = np.load('/work/x_src_16.npy')  # This is standardized? No, x_src_16.npy is standardized (x = (p-0.5)/0.25). Need original photos.
# We saved the original photos as x_src_16, but we need the original p in [0,1]. Let's regenerate.
np.random.seed(42)
n = 16
photos = np.random.rand(n, 3, 64, 64).astype(np.float64)

# Compute no-blur camera images (with gamma)
cam_noblur = np.empty_like(photos)
for i in range(n):
    cam_noblur[i] = camera_process_noblur(photos[i], apply_gamma=True)

# Standardise
x_src = (photos - 0.5) / 0.25
x_noblur = (cam_noblur - 0.5) / 0.25

# Flatten
x_src_flat = x_src.reshape(n, -1)
x_noblur_flat = x_noblur.reshape(n, -1)

np.save('/work/x_src_16_v2.npy', x_src_flat)
np.save('/work/x_noblur_16.npy', x_noblur_flat)

print("Saved 16 original and no-blur camera images.")
