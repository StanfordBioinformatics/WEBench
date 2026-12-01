# WHY: Design conv1 to match the output statistics of source conv1 via optimal linear filter.
import numpy as np
from numpy.fft import fft2, ifft2, fftfreq
from scipy.signal import correlate2d, convolve2d
import warnings
warnings.filterwarnings('ignore')

# Source weights
conv1_w = W['conv1_w']  # (32,3,3,5)
conv1_b = W['conv1_b']
cam_blur = W['cam_blur']
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']
cam_noise = W['cam_noise']

H, W_img = 64, 64

# 1. Estimate signal power sigma_p^2 from source conv1.
norms_sq = np.sum(conv1_w.reshape(32, -1)**2, axis=1)
sigma_p_sq = 1.0 / np.mean(norms_sq)
print("sigma_p^2:", sigma_p_sq)

# 2. Build the camera linear approximation: y = K * p + noise (in standardized space).
# Blur: separable, frequency response H1(f) = FFT(blur_kernel_centered)
h = cam_blur
# Center the blur kernel in a 64-length array for proper phase (zero phase, since symmetric)
h_centered = np.zeros(H)
h_centered[0] = h[5]
for k in range(1, 6):
    h_centered[k] = h[5+k]
    h_centered[H-k] = h[5-k]
H1 = np.fft.fft(h_centered)  # real, zero-phase
H_blur_2d = np.outer(H1, H1)  # (64,64)

# Color mix and gain: K_color = diag(gamma) * g * M  (in standardized space, linearized)
# Actually, from earlier: dx_y/dx_p = diag(gamma) * g * M * blur? Wait.
# We had: x_y = 4y-2, y = 0.5(2v)^gamma, v = u = 0.5 + g M (b-0.5), b = blur(p).
# Linearize: d x_y / d x_p = diag(gamma) * g * M * blur. Because:
# x_y = 4y-2. y = 0.5 (2v)^gamma. dv/dp = g M * blur. dy/dv = gamma * (2v)^{gamma-1}. At v=0.5, dy/dv = gamma * 1^{gamma-1} = gamma. So dy/dv = gamma. Then dx_y/dv = 4 * gamma. And dv/dx_p = d/dx_p (u)? u = 0.5 + g M (b-0.5). x_p = 4p-2 => p = (x_p+2)/4. b = blur(p). Since blur is linear, db/dx_p = blur / 4. So du/dx_p = g M * (1/4) blur = (g/4) M blur. Then dx_y/dx_p = (dx_y/du) * (du/dx_p) = (4 gamma) * (g/4) M blur = gamma * g M blur.
# So K_linear = diag(gamma) @ (g * M) @ blur. In frequency domain: K(f) = diag(gamma) @ (g * M) * H_blur(f).
S = np.diag(cam_gamma)
M = cam_mix
g = cam_gain
K_color = g * S @ M  # (3,3)  Wait: diag(gamma) * g * M = g * diag(gamma) @ M? Actually, (4 gamma) * (g/4) = gamma * g. So it's g * diag(gamma) @ M.
K_color = g * (S @ M)  # (3,3)
# So K_f = K_color * H_blur(f)  (scalar times matrix)

# 3. Compute expected cross-spectra S_xy and S_yy using white noise prior for x_p.
# x_p is white with variance sigma_p_sq per channel, independent across channels.
S_xx_f = sigma_p_sq * np.eye(3)  # constant white spectrum
# S_yy_f = K_f @ S_xx_f @ K_f^T + noise? We'll add noise variance.
# Noise in x_y from sensor noise: we computed noise_var_x earlier.
noise_var_x = 16 * (cam_gamma**2) * (cam_noise[0]**2 + cam_noise[1]**2 * 0.5)
C_n = np.diag(noise_var_x)  # (3,3)
# S_yy_f = K_f @ S_xx_f @ K_f^T + C_n  (since noise is white and independent)
# S_xy_f = S_xx_f @ K_f^T  (since x_p is the signal)

# Wiener filter G(f) = S_xy_f @ inv(S_yy_f)
# G(f) = S_xx_f @ K_f^T @ inv( K_f @ S_xx_f @ K_f^T + C_n )
# Since S_xx_f = sigma_p_sq * I, this simplifies.

sigma2 = sigma_p_sq
G_f = np.zeros((H, W_img, 3, 3), dtype=complex)
for fx in range(H):
    for fy in range(W_img):
        K_val = K_color * H_blur_2d[fx, fy]  # (3,3) complex? H_blur_2d is real.
        # K_val is real.
        S_yy = sigma2 * (K_val @ K_val.T) + C_n
        S_xy = sigma2 * K_val.T  # since S_xx = sigma2*I, S_xy = S_xx @ K^T = sigma2 * K^T
        try:
            G_val = S_xy @ np.linalg.inv(S_yy)
        except np.linalg.LinAlgError:
            G_val = np.zeros((3,3))
        G_f[fx, fy] = G_val

# 4. Compute target frequency response for new conv1.
# W_new[o,j](f) = sum_i W_src[o,i](f) * G_f[i,j](f)
# First, compute W_src_f for each output channel.
# We need the frequency response of each source kernel with the correct phase (cross-correlation, no flip).
# For cross-correlation with stride 1 (ignoring stride for filter design), the frequency response is the FFT of the kernel with its origin at top-left? Actually, cross-correlation: y[h,w] = sum_{i,j} w[i,j] x[h+i, w+j]. In frequency domain, Y(f) = X(f) * conj(W(f))? Let's derive: cross-correlation is convolution with flipped kernel. So if we define W_f = fft2(w) (with w positioned at top-left), then convolution with w gives X * W_f. Cross-correlation gives X * conj(W_f). Since the source network uses cross-correlation, the effective transfer function is conj(W_f). But we are going to design W_new such that for the same input, the output of new cross-correlation matches the output of source cross-correlation after inverse camera. Since both use cross-correlation, the phase convention will cancel if we use the same convention for both. So we can just set W_new_f = W_src_f @ G_f^T? Actually, we want: output_new = cross-corr(x_y, w_new) = IFFT( X_y * conj(W_new_f) ). We want this to equal output_src = cross-corr(x_p, w_src) = IFFT( X_p * conj(W_src_f) ). And X_p ≈ G * X_y. So X_p = G @ X_y. Then output_src ≈ conj(W_src_f) @ (G @ X_y) = (G^T @ conj(W_src_f)) @ X_y? Wait, dimensions: X_p is (3,1), G is (3,3). So X_p[i] = sum_j G[i,j] X_y[j].
# output_src[o] = sum_i conj(W_src_f[o,i]) * X_p[i] = sum_i conj(W_src_f[o,i]) * sum_j G[i,j] X_y[j] = sum_j (sum_i G[i,j] conj(W_src_f[o,i])) X_y[j].
# We want output_new[o] = sum_j conj(W_new_f[o,j]) X_y[j].
# So conj(W_new_f[o,j]) = sum_i G[i,j] conj(W_src_f[o,i]).
# => W_new_f[o,j] = sum_i conj(G[i,j]) * W_src_f[o,i]  (taking conjugate of both sides).
# Since G is real? In our case, G is real in frequency domain because H_blur is real and zero-phase, and S_xx, C_n are real. So G is real. Thus W_new_f[o,j] = sum_i G[i,j] * W_src_f[o,i].

# So we need W_src_f for each kernel.
# To get the correct phase, we must place the kernel in the same coordinate system as the input. The input is 64x64. The cross-correlation with zero padding and stride 2: the kernel is applied starting at the top-left corner of the (padded) input. For frequency response, we can zero-pad the kernel to 64x64 with the kernel at the top-left corner (indices 0..2, 0..4). Then the cross-correlation output at full resolution (stride 1) would be the inverse FFT of X * conj(W_padded_f). With stride 2, it's the same but downsampled. For designing the filter, we can ignore stride and just match the full-resolution outputs, then the stride will automatically be handled. But careful: the source network's conv1 uses stride 2. If we design W_new to match the full-resolution output, then after stride 2 it should also match. So we can just work at full resolution.

# Let's compute W_src_f for all kernels, with zero-padding at top-left.
W_src_f = np.zeros((32, 3, H, W_img), dtype=complex)
for o in range(32):
    for i in range(3):
        kernel = conv1_w[o, i, :, :]  # (3,5)
        padded = np.zeros((H, W_img))
        padded[0:3, 0:5] = kernel
        W_src_f[o, i] = fft2(padded)

# Now compute W_new_f = W_src_f * G^T (sum over i)
W_new_f = np.zeros((32, 3, H, W_img), dtype=complex)
for o in range(32):
    for j in range(3):
        for i in range(3):
            W_new_f[o, j] += W_src_f[o, i] * G_f[:, :, i, j]  # G[i,j] real

# 5. Inverse FFT to get spatial kernels, then extract central 3x5 region.
# The resulting spatial kernel will be large. We need to truncate to 3x5.
# However, the inverse FFT will give a kernel that is 64x64, but we need a 3x5 kernel that approximates it.
# We can simply take the 3x5 top-left corner? That would correspond to the same position as the source kernel. But the convolution of source kernel with G will spread the support. To approximate, we can extract the region that corresponds to the same "anchor" point. Since we used top-left padding, the resulting kernel's origin is at top-left. The cross-correlation with this kernel will produce an output that is the convolution of the input with the flipped kernel? Actually, we need to be consistent: we placed the source kernel at top-left, meaning the cross-correlation computes sum_{i,j} w[i,j] x[m+i, n+j]. So the effective impulse response is w[i,j] at offset (i,j). The frequency response is conj(W_f) as we derived. After applying G, the new kernel w_new placed at top-left will have frequency response W_new_f, and its cross-correlation will use conj(W_new_f). That's consistent. So we can just take the first 3 rows and 5 columns of the spatial kernel obtained from ifft2(W_new_f). However, the ifft2 returns a kernel where the origin is at the top-left corner of the 64x64 block. That matches our padding. So the first 3x5 block of the spatial kernel corresponds to the same support as the source kernel. But wait, the spatial kernel from ifft2 is the inverse FFT of W_new_f, which is the frequency response of the cross-correlation kernel (not its conjugate). The cross-correlation uses the kernel as is (no flip). So the spatial kernel we get from ifft2(W_new_f) is exactly the kernel to use in cross-correlation. Its top-left 3x5 block is the approximation. Let's try that.

spatial_new = np.zeros((32, 3, H, W_img))
for o in range(32):
    for j in range(3):
        spatial_new[o, j] = ifft2(W_new_f[o, j]).real

# Extract 3x5 from top-left
new_conv1_w = spatial_new[:, :, :3, :5].copy()
print("new_conv1_w shape:", new_conv1_w.shape)
print("new_conv1_w min/max:", new_conv1_w.min(), new_conv1_w.max())

# 6. Adjust conv1_b to match the mean output.
# We need to compute the expected value of source conv1 output for x_p=0 (which is 0), which is just conv1_b (before ReLU).
# For new conv1, the expected value for x_y=0? But x_y=0 corresponds to y=0.5, which is not the mean of y. The mean of x_y is not zero (as we computed). So we should compute the expected output of new_conv1 for the actual mean of x_y, and subtract the difference from conv1_b.
# We can estimate the mean of x_y by sampling as before, or compute it analytically from the camera model with uniform p.
# We'll sample again quickly.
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
    v = u  # no noise
    v = np.clip(v, 0, 1)
    y = 0.5 * (2 * v) ** cam_gamma.reshape(3, 1, 1)
    return y

y_samples = np.empty_like(p_samples)
for i in range(n_samples):
    y_samples[i] = camera_process(p_samples[i])
x_y_samples = (y_samples - 0.5) / 0.25

# Compute mean of x_y
mu_y = np.mean(x_y_samples, axis=0)  # (3,64,64)

# Compute mean output of source conv1 for x_p=0: source_conv1(0) = conv1_b (before ReLU).
# Compute mean output of new conv1 for x_y = mu_y:
# We need to apply new_conv1_w to mu_y with stride 2, padding (1,2).
def conv2d_stride2(x, w, b, padding):
    C, H, W = x.shape
    O, _, kH, kW = w.shape
    pH, pW = padding
    x_pad = np.pad(x, ((0,0), (pH, pH), (pW, pW)), mode='constant', constant_values=0)
    H_out = (H + 2*pH - kH) // 2 + 1
    W_out = (W + 2*pW - kW) // 2 + 1
    out = np.zeros((O, H_out, W_out))
    for o in range(O):
        for c in range(C):
            corr = correlate2d(x_pad[c], w[o,c], mode='valid')
            out[o] += corr[::2, ::2]
    out += b[:, None, None]
    return out

mean_out_new = conv2d_stride2(mu_y, new_conv1_w, np.zeros(32), padding=(1,2))
# The expected output of source conv1 for input with mean 0 is conv1_b (since source input mean is 0).
# We want new_conv1(mu_y) + new_conv1_b = source_conv1(0) = conv1_b_src.
# So new_conv1_b = conv1_b_src - mean_out_new.
# But wait: the source input mean is 0 (since x_p = 4p-2, and p has mean 0.5, so x_p mean = 0). The camera input x_y has mean mu_y. So we want the expected output of new conv1 to match the expected output of source conv1. However, the source conv1 output mean is not exactly conv1_b, because the input x_p has variance but mean 0. Since conv1 is linear, the mean of output is conv1_w * mean(x_p) + conv1_b = conv1_b. So that's correct. For new conv1, the mean of output is conv1_w * mean(x_y) + new_conv1_b. We want this to equal conv1_b_src. So new_conv1_b = conv1_b_src - conv1_w * mean(x_y). We computed mean_out_new = conv1_w * mean(x_y) (with stride). So new_conv1_b = conv1_b_src - mean_out_new.

# But careful: the source conv1_b was trained with BN folded, so the expected output before ReLU is not necessarily conv1_b? Actually, BN folded into convolution: the output is w * x + b, where b includes the BN shift. The mean of output for the training distribution is 0? BN ensures that the output has mean 0 and variance 1 before ReLU. After folding, the bias b is set such that for the training distribution, the mean output is 0. So for the source network, when fed with training photos, the mean of conv1 output (before ReLU) is approximately 0. So we should not match the mean to conv1_b_src, but rather ensure that the mean of new conv1 output (before ReLU) is 0 for the camera images. So we need to set new_conv1_b such that E[ new_conv1(x_y) ] = 0. Thus new_conv1_b = - mean_out_new (where mean_out_new = conv1_w * mean(x_y)). Wait, mean_out_new was computed with b=0. So new_conv1_b = - mean_out_new. But then we also need to consider that the source conv1_b already has some value. Actually, we want the distribution of activations to match. The simplest is to set new_conv1_b = - mean_out_new, which centers the pre-ReLU activations at 0. The source conv1_b also centers at 0 for its training distribution. So we should set new_conv1_b = - mean_out_new. However, the source conv1_b is not exactly 0; it's the folded BN bias. But if we set new_conv1_b = - mean_out_new, the mean will be 0. That should be fine.

# Let's compute mean_out_new and set new_conv1_b = - mean_out_new.
new_conv1_b = -np.mean(mean_out_new, axis=(1,2))  # average over spatial dims
print("new_conv1_b[:5]:", new_conv1_b[:5])

# 7. Build candidate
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

np.savez('/work/answer_wiener.npz', **new_weights)
print("Saved Wiener candidate.")
