# WHY: Compute deblur filter and apply to conv1 with correct indexing.
import numpy as np
from scipy.ndimage import convolve1d, convolve

cam_blur = W['cam_blur']  # 11
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']

# 1D deblur via Wiener
h = cam_blur
M_fft = 128  # enough for 64x64 image
H = np.fft.fft(h, n=M_fft)
eps = 0.01
G_freq = np.conj(H) / (np.abs(H)**2 + eps)
g = np.fft.ifft(G_freq).real
# Shift to center
g = np.fft.fftshift(g)
# Truncate to length 21 (arbitrary, but enough to capture main lobe)
L = 21
start = M_fft//2 - L//2
g = g[start:start+L]
# Normalize sum to 1
g = g / g.sum()
print("1D deblur filter sum:", g.sum())
print("1D deblur filter:\n", g)

# 2D deblur filter
D = np.outer(g, g)
print("D shape:", D.shape)
print("D sum:", D.sum())

# A0 matrix: (1/G) * M^{-1} * diag(1/gamma)
G = cam_gain
M_inv = np.linalg.inv(cam_mix)
A0 = (1.0/G) * M_inv @ np.diag(1.0/cam_gamma)
print("A0:\n", A0)

# Old conv1 weights
old_w = W['conv1_w']  # (32, 3, 3, 5)
old_b = W['conv1_b']  # (32,)
print("old_w shape:", old_w.shape)

# Mix channels: new_w_mixed[o, k] = sum_j old_w[o, j] * A0[j, k]
# old_w[o, j, h, w]; A0[j, k]
new_w_mixed = np.einsum('ojhw,jk->okhw', old_w, A0)
print("new_w_mixed shape:", new_w_mixed.shape)

# Now convolve each 3x5 kernel with D and extract central 3x5
new_w = np.zeros_like(old_w)
Lh, Lw = D.shape  # (21, 21)
for o in range(32):
    for k in range(3):
        kernel = new_w_mixed[o, k]  # 3x5
        # Full convolution with D
        full = convolve(kernel, D, mode='constant', cval=0.0)  # this uses scipy.ndimage.convolve? We imported convolve from scipy.ndimage? Actually we need scipy.signal.convolve2d for full 2D convolution. Let's use scipy.signal.convolve2d.
        # We'll do it manually using scipy.signal.convolve2d
        from scipy.signal import convolve2d
        full = convolve2d(kernel, D, mode='full')
        # full shape: (3+Lh-1, 5+Lw-1) = (23, 25)
        # Extract central 3x5: top-left at (Lh//2, Lw//2) = (10, 10) if Lh=21?
        # Actually Lh//2 = 10. So rows 10:13, cols 10:15.
        extracted = full[Lh//2 : Lh//2+3, Lw//2 : Lw//2+5]
        new_w[o, k] = extracted

print("New conv1_w max abs:", np.max(np.abs(new_w)))
print("New conv1_w min:", np.min(new_w))

# Bias: keep unchanged for now (no constant offset since A0 doesn't shift, and D sums to 1)
new_b = old_b.copy()

# Save candidate
candidate = {}
for name in W.keys():
    if name.startswith('cam_'):
        continue
    if name == 'conv1_w':
        candidate[name] = new_w
    elif name == 'conv1_b':
        candidate[name] = new_b
    else:
        candidate[name] = W[name].copy()

np.savez('/work/candidate_deblur2.npz', **candidate)
print("Saved candidate_deblur2.npz")
