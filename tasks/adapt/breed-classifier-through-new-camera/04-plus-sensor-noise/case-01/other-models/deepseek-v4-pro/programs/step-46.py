# WHY: Design Wiener filter with a natural-image-like power spectrum assumption (1/f^2 + const).
import numpy as np
from numpy.fft import fft2, ifft2, fftfreq
from scipy.signal import correlate2d
import warnings
warnings.filterwarnings('ignore')

# Source weights
conv1_w = W['conv1_w']  # (32, 3, 3, 5)
conv1_b = W['conv1_b']
cam_blur = W['cam_blur']
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']
cam_noise = W['cam_noise']

H, W_img = 64, 64

# 1. Compute mean power of source conv1 filters
# Place each 3x5 kernel at top-left of 64x64, take FFT, compute squared magnitude.
mean_power = np.zeros((H, W_img))
for o in range(32):
    power_o = np.zeros((H, W_img))
    for i in range(3):
        kernel = conv1_w[o, i, :, :]
        padded = np.zeros((H, W_img))
        padded[0:3, 0:5] = kernel
        ft = fft2(padded)
        power_o += np.abs(ft)**2
    mean_power += power_o
mean_power /= 32  # average over output channels, summed over input channels? Actually we summed over i, so this is sum_i |W_{o,i}|^2 averaged over o.

# 2. Assume signal power spectrum S(f) = c / (f_r^2 + f_0^2)
f_x = fftfreq(H) * H  # cycles per 64
f_y = fftfreq(W_img) * W_img
fx, fy = np.meshgrid(f_y, f_x)  # shape (64,64)
f_r = np.sqrt(fx**2 + fy**2)
f0 = 2.0  # low-frequency plateau
S_prior = 1.0 / (f_r**2 + f0**2)
# Avoid division by zero at DC: set f_r[0,0] to something small? f_r[0,0]=0, so S is large but finite.
S_prior[0,0] = S_prior[0,1]  # just copy neighbor

# Scale S_prior so that total variance = 1: sum_{f} S(f) * mean_power(f) * df = 1
# Since DFT sums are unnormalized, we need to account for that. The variance of output is (1/N^2) sum_f S(f) * |W(f)|^2? Actually, Parseval: sum_{x} |y[x]|^2 = (1/N) sum_f |Y(f)|^2 for 1D. For 2D, sum |y|^2 = (1/(H*W)) sum_f |Y(f)|^2. So the output variance (mean over spatial positions) = (1/(H*W)^2) sum_f S(f) * |W(f)|^2? Let's derive: y = ifft2(W * X). The energy in spatial domain is (1/(HW)) sum_f |W X|^2. If X is random with E[|X(f)|^2] = S(f), then E[ sum_x |y[x]|^2 ] = (1/(HW)) sum_f |W(f)|^2 S(f). The variance (per pixel) is that divided by HW. So var = (1/(HW)^2) sum_f |W(f)|^2 S(f). But BN ensures var = 1 for each channel. So we want (1/(HW)^2) sum_f mean_power(f) * S(f) = 1. Thus sum_f mean_power(f) S(f) = (HW)^2.
# So we set c such that sum_f mean_power(f) * c * S_prior(f) = (H*W_img)**2.
c = (H*W_img)**2 / np.sum(mean_power * S_prior)
S_f = c * S_prior
print("Signal spectrum scale c:", c)
print("Check variance:", np.sum(mean_power * S_f) / (H*W_img)**2)

# 3. Camera linear model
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

# Noise variance in x_y
noise_var_x = 16 * (cam_gamma**2) * (cam_noise[0]**2 + cam_noise[1]**2 * 0.5)
C_n = np.diag(noise_var_x)

# 4. Wiener filter G(f) = S_xx(f) K^H (K S_xx(f) K^H + C_n)^{-1}
# Here S_xx(f) is the signal covariance for x_p. We assume x_p has independent channels with equal power spectrum S_f(f). So S_xx(f) = S_f(f) * I_3 (ignoring channel correlations). But we might want to include channel correlations. For simplicity, assume independent.
# Then G = S_f * K^T (K * S_f * K^T + C_n)^{-1}
G_f = np.zeros((H, W_img, 3, 3), dtype=complex)
eps = 1e-6
for fx in range(H):
    for fy in range(W_img):
        K_val = K_color * H_blur_2d[fx, fy]  # (3,3)
        S_val = S_f[fx, fy]
        S_xx_mat = S_val * np.eye(3)
        S_yy_mat = K_val @ S_xx_mat @ K_val.T + C_n
        S_xy_mat = S_xx_mat @ K_val.T
        try:
            G_val = S_xy_mat @ np.linalg.inv(S_yy_mat + eps * np.eye(3))
        except np.linalg.LinAlgError:
            G_val = np.zeros((3,3))
        G_f[fx, fy] = G_val

# 5. Target frequency response for new conv1: W_new = W_src * G^T (sum over i)
# First compute W_src_f
W_src_f = np.zeros((32, 3, H, W_img), dtype=complex)
for o in range(32):
    for i in range(3):
        kernel = conv1_w[o, i, :, :]
        padded = np.zeros((H, W_img))
        padded[0:3, 0:5] = kernel
        W_src_f[o, i] = fft2(padded)

W_new_f = np.zeros((32, 3, H, W_img), dtype=complex)
for o in range(32):
    for j in range(3):
        for i in range(3):
            W_new_f[o, j] += W_src_f[o, i] * G_f[:, :, i, j]  # G is real? It's complex because K_val is real? H_blur is real, so K_val is real, S_f is real, so G is real. But we keep complex for safety.

# 6. Inverse FFT to get spatial kernels, truncate to 3x5
spatial_new = np.zeros((32, 3, H, W_img))
for o in range(32):
    for j in range(3):
        spatial_new[o, j] = ifft2(W_new_f[o, j]).real

new_conv1_w = spatial_new[:, :, :3, :5].copy()
print("new_conv1_w min/max:", new_conv1_w.min(), new_conv1_w.max())

# 7. Adjust conv1_b to center the pre-ReLU activations.
# Compute expected output mean for camera images with mean mu_y.
# We'll estimate mu_y by sampling as before.
np.random.seed(9999)
n_samples = 2000
sigma_p_sq = 1.0 / np.mean(np.sum(conv1_w.reshape(32, -1)**2, axis=1))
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

mean_out_new = conv2d_stride2(mu_y, new_conv1_w, np.zeros(32), padding=(1,2))
new_conv1_b = -np.mean(mean_out_new, axis=(1,2))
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

np.savez('/work/answer_wiener2.npz', **new_weights)
print("Saved Wiener2 candidate.")
