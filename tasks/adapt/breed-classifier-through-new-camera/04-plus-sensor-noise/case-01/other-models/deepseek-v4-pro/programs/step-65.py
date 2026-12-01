# WHY: Fix syntax and compute optimal lambda for Wiener filter, then build candidate.
import numpy as np
from numpy.fft import fft2, ifft2, fftfreq
import warnings
warnings.filterwarnings('ignore')

conv1_w_src = W['conv1_w']  # (32,3,3,5)
conv1_b_src = W['conv1_b']
cam_blur = W['cam_blur']
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']
cam_noise = W['cam_noise']

H, W_img = 64, 64

# 1. Source norm
norm_src_sq = np.sum(conv1_w_src**2)
print("Source conv1 norm^2:", norm_src_sq)

# 2. Camera frequency response
h = cam_blur
h_centered = np.zeros(H)
h_centered[0] = h[5]
for k in range(1, 6):
    h_centered[k] = h[5+k]
    h_centered[H-k] = h[5-k]
H1 = np.fft.fft(h_centered)
H_blur_2d = np.outer(H1, H1)

S_mat = np.diag(cam_gamma)
M = cam_mix
g = cam_gain
K_color = g * (S_mat @ M)  # (3,3)

# Noise variance in x_y (spatial domain, per pixel)
noise_var_x = 16 * (cam_gamma**2) * (cam_noise[0]**2 + cam_noise[1]**2 * 0.5)

# Signal prior: white with variance sigma_p_sq per pixel
sigma_p_sq = 0.4337040060077052
S_xx_val = sigma_p_sq * H * W_img  # DFT domain power per frequency
S_nn_val = noise_var_x * H * W_img

# 3. Compute W_src_f
W_src_f = np.zeros((32, 3, H, W_img), dtype=complex)
for o in range(32):
    for i in range(3):
        kernel = conv1_w_src[o, i, :, :]
        padded = np.zeros((H, W_img))
        padded[0:3, 0:5] = kernel
        W_src_f[o, i] = fft2(padded)

# 4. Function to compute norm and G for given lambda
def compute_norm_and_G(lambda_val):
    G_f = np.zeros((H, W_img, 3, 3), dtype=complex)
    for fx in range(H):
        for fy in range(W_img):
            K_val = K_color * H_blur_2d[fx, fy]
            S_xx_mat = S_xx_val * np.eye(3)
            S_nn_mat = S_nn_val * np.eye(3)
            S_yy_mat = K_val @ S_xx_mat @ K_val.T + S_nn_mat
            S_xy_mat = S_xx_mat @ K_val.T
            reg = lambda_val * np.eye(3)
            G_val = S_xy_mat @ np.linalg.inv(S_yy_mat + reg)
            G_f[fx, fy] = G_val
    # Compute W_new_f = W_src_f @ G^T
    W_new_f = np.zeros((32, 3, H, W_img), dtype=complex)
    for o in range(32):
        for j in range(3):
            for i in range(3):
                W_new_f[o, j] += W_src_f[o, i] * G_f[:, :, i, j]
    # Spatial norm squared
    norm_sq = np.sum(np.abs(W_new_f)**2) / (H * W_img)
    return norm_sq, G_f, W_new_f

# 5. Binary search for lambda
low = 0.0
high = 1e8
for it in range(50):
    mid = (low + high) / 2
    norm_mid, _, _ = compute_norm_and_G(mid)
    if norm_mid > norm_src_sq:
        low = mid
    else:
        high = mid
    if high - low < 1e-5 * mid:
        break
print(f"Iter {it}: low={low:.2f}, high={high:.2f}, mid={mid:.2f}, norm_mid={norm_mid:.4f}")

lambda_opt = high
norm_opt, G_f_opt, W_new_f_opt = compute_norm_and_G(lambda_opt)
print("Optimal lambda:", lambda_opt)
print("Norm with optimal lambda:", norm_opt)

# 6. Extract spatial kernels from W_new_f_opt
spatial_new = np.zeros((32, 3, H, W_img))
for o in range(32):
    for j in range(3):
        spatial_new[o, j] = ifft2(W_new_f_opt[o, j]).real

new_conv1_w = spatial_new[:, :, :3, :5].copy()
print("new_conv1_w min/max:", new_conv1_w.min(), new_conv1_w.max())

# 7. Adjust bias: we want new_conv1(x_y) to have zero mean, assuming x_y has mean mu_y.
# Estimate mu_y by sampling.
np.random.seed(12345)
n_samples = 1000
x_p_samples = np.random.randn(n_samples, 3, H, W_img).astype(np.float64) * np.sqrt(sigma_p_sq)
p_samples = x_p_samples / 4.0 + 0.5
p_samples = np.clip(p_samples, 0, 1)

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

y_samples = np.empty_like(p_samples)
for i in range(n_samples):
    y_samples[i] = camera_process(p_samples[i])
x_y_samples = (y_samples - 0.5) / 0.25
mu_y = np.mean(x_y_samples, axis=0)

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

# 8. Build candidate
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

np.savez('/work/answer_wiener_reg.npz', **new_weights)
print("Saved Wiener_reg candidate.")
