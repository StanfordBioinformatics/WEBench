# WHY: Compute the expected mean of y (camera output) under uniform prior on p, and adjust conv1_b to align the mean of conv1 output with source on original.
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

# Sample from uniform prior on p
np.random.seed(777)
n_samples = 200
p_samples = np.random.rand(n_samples, 3, 64, 64).astype(np.float64)

# Compute camera images without noise
y_samples = np.empty_like(p_samples)
for i in range(n_samples):
    y_samples[i] = camera_process(p_samples[i], noise=None)

# Compute mean of y (in standardized space)
y_std = (y_samples - 0.5) / 0.25  # shape (n, 3, 64, 64)
mean_y_std = np.mean(y_std, axis=0)  # (3, 64, 64)
print("Mean y_std per channel:", mean_y_std.mean(axis=(1,2)))

# Source conv1 on original p (mean of p is 0.5, so x_p = 0)
# So E[source_conv1(p)] = source_conv1(0) = conv1_b (since conv1_w * 0 = 0, but wait, conv1_w applied to constant 0 gives 0, so output is just conv1_b after ReLU? Actually, before ReLU, it's conv1_b. After ReLU, it's ReLU(conv1_b). So the mean of source_conv1(p) before ReLU is conv1_b.
# For our conv1 on y, the mean before ReLU is conv1_w * mean_y_std + conv1_b.
# We want these to be equal (before ReLU), so we need new_conv1_b = old_conv1_b - conv1_w * mean_y_std.
# But conv1_w * mean_y_std is the convolution applied to the mean image. Let's compute that.
old_conv1_w = W['conv1_w']  # (32,3,3,5)
old_conv1_b = W['conv1_b']  # (32,)

# We need to apply old_conv1_w to mean_y_std. Since mean_y_std is (3,64,64), we need to perform the convolution with stride 2, padding (1,2).
# We'll write a quick conv2d function.
from scipy.signal import correlate2d

def conv2d_stride2(x, w, b, padding):
    # x: (C, H, W), w: (O, C, kH, kW), b: (O,)
    # padding: (pH, pW)
    C, H, W = x.shape
    O, _, kH, kW = w.shape
    pH, pW = padding
    # pad x
    x_pad = np.pad(x, ((0,0), (pH, pH), (pW, pW)), mode='constant', constant_values=0)
    H_out = (H + 2*pH - kH) // 2 + 1
    W_out = (W + 2*pW - kW) // 2 + 1
    out = np.zeros((O, H_out, W_out))
    for o in range(O):
        for c in range(C):
            # cross-correlation
            corr = correlate2d(x_pad[c], w[o,c], mode='valid')
            # stride 2
            out[o] += corr[::2, ::2]
    out += b[:, None, None]
    return out

# Compute mean_y_std (3,64,64) -> output before ReLU
mean_out = conv2d_stride2(mean_y_std, old_conv1_w, np.zeros_like(old_conv1_b), padding=(1,2))
print("Mean output shape:", mean_out.shape)  # (32, 32, 32)
# The shift we need to subtract from bias: shift = mean_out (since old_conv1_b is already included in source? Wait, we want new_conv1_b such that:
# new_conv1_w * mean_y_std + new_conv1_b = old_conv1_b.
# If we keep new_conv1_w = old_conv1_w, then new_conv1_b = old_conv1_b - mean_out.
# Let's compute mean_out per channel (average over spatial dims)
mean_out_per_ch = mean_out.mean(axis=(1,2))  # (32,)
print("Mean out per channel:", mean_out_per_ch[:5])

# New bias
new_conv1_b = old_conv1_b - mean_out_per_ch
print("Old conv1_b[:5]:", old_conv1_b[:5])
print("New conv1_b[:5]:", new_conv1_b[:5])

# Build candidate
new_weights = {}
for name, arr in W.items():
    if name.startswith('cam_'):
        continue
    if name == 'conv1_b':
        new_weights[name] = new_conv1_b.astype(np.float64)
    else:
        new_weights[name] = arr.astype(np.float64)

np.savez('/work/answer_bias.npz', **new_weights)
print("Saved bias-corrected candidate.")
