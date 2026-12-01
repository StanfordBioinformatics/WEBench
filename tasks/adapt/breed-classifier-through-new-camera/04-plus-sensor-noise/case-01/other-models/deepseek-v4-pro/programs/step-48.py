# WHY: Compute variance scaling factors and apply to conv1 weights.
import numpy as np
from scipy.signal import correlate2d

# Source weights
conv1_w_src = W['conv1_w']  # (32,3,3,5)
conv1_b_src = W['conv1_b']
cam_blur = W['cam_blur']
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']

H, W_img = 64, 64

# 1. Estimate sigma_p_sq from source conv1
norms_sq = np.sum(conv1_w_src.reshape(32, -1)**2, axis=1)
sigma_p_sq = 1.0 / np.mean(norms_sq)

# 2. Generate samples to compute variance of x_y
np.random.seed(7777)
n_samples = 5000
x_p_samples = np.random.randn(n_samples, 3, H, W_img).astype(np.float64) * np.sqrt(sigma_p_sq)
p_samples = x_p_samples / 4.0 + 0.5
p_samples = np.clip(p_samples, 0, 1)

def apply_blur(ch, kernel):
    klen = len(kernel)
    pad = klen // 2
    ch_pad_h = np.pad(ch, ((pad, pad), (0, 0)), mode='reflect')
    out_h = np.zeros_like(ch)
    for i in range(H):
        out_h[i, :] = np.sum(ch_pad_h[i:i+klen, :] * kernel[:, None], axis=0)
    out_h_pad_w = np.pad(out_h, ((0, 0), (pad, pad)), mode='reflect')
    out = np.zeros_like(ch)
    for j in range(W_img):
        out[:, j] = np.sum(out_h_pad_w[:, j:j+klen] * kernel[None, :], axis=1)
    return out

def camera_process(p):
    b = np.empty_like(p)
    for c in range(3):
        b[c] = apply_blur(p[c], cam_blur)
    b_flat = b.reshape(3, -1)
    u_flat = 0.5 + cam_gain * (cam_mix @ (b_flat - 0.5))
    u = u_flat.reshape(3, H, W_img)
    v = np.clip(u, 0, 1)
    y = 0.5 * (2 * v) ** cam_gamma.reshape(3, 1, 1)
    return y

y_samples = np.empty_like(p_samples)
for i in range(n_samples):
    y_samples[i] = camera_process(p_samples[i])
x_y_samples = (y_samples - 0.5) / 0.25

var_x_p = np.var(x_p_samples, axis=(0,2,3))
var_x_y = np.var(x_y_samples, axis=(0,2,3))
scales = np.sqrt(var_x_p / var_x_y)
print("Scales:", scales)

# 3. Compute mean of x_y
mu_y = np.mean(x_y_samples, axis=0)

# 4. Create new conv1_w by scaling input channels
new_conv1_w = conv1_w_src * scales[None, :, None, None]

# 5. Compute new conv1_b to zero the mean output
def conv2d_stride2(x, w, b, padding):
    C, H_in, W_in = x.shape
    O, _, kH, kW = w.shape
    pH, pW = padding
    x_pad = np.pad(x, ((0,0), (pH, pH), (pW, pW)), mode='constant', constant_values=0)
    H_out = (H_in + 2*pH - kH) // 2 + 1
    W_out = (W_in + 2*pW - kW) // 2 + 1
    out = np.zeros((O, H_out, W_out))
    for o in range(O):
        for c in range(C):
            corr = correlate2d(x_pad[c], w[o,c], mode='valid')
            out[o] += corr[::2, ::2]
    out += b[:, None, None]
    return out

mean_out = conv2d_stride2(mu_y, new_conv1_w, np.zeros(32), padding=(1,2))
new_conv1_b = -np.mean(mean_out, axis=(1,2))
print("new_conv1_b[:5]:", new_conv1_b[:5])

# 6. Build candidate
new_weights = {}
for name, arr in W.items():
    if name.startswith('cam_'):
        continue
    if name == 'conv1_w':
        new_weights[name] = new_conv1_w.astype(np.float64)
    elif name == 'conv1_b':
        new_weights[name] = new_conv1_b.astype(np.float64)
    else:
        new_weights[name] = arr.astype(np.float64)

np.savez('/work/answer_scale.npz', **new_weights)
print("Saved scale candidate.")
