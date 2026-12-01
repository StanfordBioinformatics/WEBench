# WHY: Design new conv1 via regularized Wiener filter, with regularization chosen to match the norm of source conv1.
import numpy as np
from numpy.fft import fft2, ifft2, fftfreq
from scipy.signal import correlate2d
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

# 1. Compute source conv1 norm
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
H_blur_2d = np.outer(H1, H1)  # (64,64)

S_mat = np.diag(cam_gamma)
M = cam_mix
g = cam_gain
K_color = g * (S_mat @ M)  # (3,3)

# Noise variance
noise_var_x = 16 * (cam_gamma**2) * (cam_noise[0]**2 + cam_noise[1]**2 * 0.5)
C_n = np.diag(noise_var_x)

# 3. Signal prior: use 1/f^2 spectrum, scaled to match source conv1 norm? Actually, we need S_xx(f) = sigma_sq * S_f(f) * I.
# We'll use the same prior as before: white? Let's use the estimated sigma_p_sq = 0.4337, and assume white spectrum (constant).
sigma_p_sq = 0.4337040060077052
# For white spectrum, S_f(f) = sigma_p_sq for all f (but careful with FFT scaling: the variance in spatial domain is (1/(HW)) sum_f S_f? Actually, for white noise with variance sigma_p_sq per pixel, the power spectrum is constant = sigma_p_sq * (HW) because Parseval? Let's derive: if x is white noise with variance sigma_p_sq, then E[|X(f)|^2] = sigma_p_sq * HW (for 2D FFT without normalization? In numpy, FFT is unitary up to factor? Actually, numpy.fft.fft2 is not unitary; the sum of squares in spatial domain is (1/(HW)) sum_f |X(f)|^2 if we use ifft2 without scaling? Let's check: for a signal x, if X = fft2(x), then x = ifft2(X). The energy is sum |x|^2 = (1/(HW)) sum |X|^2? Actually, numpy.fft.fft2 is the standard DFT: X[k,l] = sum_{m,n} x[m,n] exp(-2pi i (k m / M + l n / N)). Then sum |x|^2 = (1/(MN)) sum |X|^2. So the variance (average energy) = (1/(MN)^2) sum |X|^2? Wait: variance = (1/(MN)) sum |x|^2 = (1/(MN)^2) sum |X|^2. So if x has variance sigma^2, then E[|X(f)|^2] = MN * sigma^2 for each frequency? Actually, for white noise with variance sigma^2, the DFT values X(f) have variance MN * sigma^2 and are uncorrelated. So the power spectrum (expected squared magnitude) is S_XX(f) = MN * sigma^2.
# In our Wiener filter derivation, we used S_xx(f) as the variance of X(f). So we should set S_xx_f = sigma_p_sq * H * W_img.
S_xx_f = sigma_p_sq * H * W_img  # scalar
print("S_xx_f:", S_xx_f)

# 4. Compute S_yy(f) and S_xy(f) for each frequency
# S_yy = K * S_xx * K^T + C_n (C_n is noise variance in x_y per channel, but is it white? Yes, sensor noise is white. The noise variance per pixel in x_y is noise_var_x. So in frequency domain, E[|N(f)|^2] = H*W_img * noise_var_x? Actually, the noise is added in spatial domain. If n has variance sigma_n^2 per pixel, then its DFT N(f) has variance H*W * sigma_n^2. So the noise power spectrum is S_nn(f) = H*W * sigma_n^2. But earlier we used C_n as the covariance in spatial domain? We need consistency.
# Let's use spatial domain statistics and convert to frequency domain properly.

# Spatial domain: x_p has covariance sigma_p_sq * I (per pixel). Blur is linear: x_b = blur(x_p). Color mix: x_v = g * M @ x_b (pixel-wise). Gamma linearized: x_y = diag(gamma) @ x_v + noise. So the overall linear model from x_p to x_y is: x_y = K_cam * x_p + noise, where K_cam is a linear operator (blur + color). In frequency domain, the blur is multiplication by H_blur(f). So the transfer function is K_f = K_color * H_blur(f) (3x3 matrix). For white noise x_p with variance sigma_p_sq per pixel, the cross-spectrum S_xp_xp(f) = sigma_p_sq * (H*W) * I (since DFT variance is H*W times spatial variance). Then S_yy(f) = K_f @ S_xp_xp(f) @ K_f^H + S_nn(f). S_nn(f) = noise_var_x * (H*W) * I (since noise is white with variance noise_var_x per pixel). And S_xy(f) = S_xp_xp(f) @ K_f^H.

# Wiener filter: G(f) = S_xy(f) @ (S_yy(f) + lambda I)^{-1}.
# After obtaining G, the target filter for new conv1 is W_new(f) = W_src(f) @ G^T? Actually, we want new_conv1(x_y) ≈ source_conv1(x_p). In frequency domain: source_conv1 output is W_src(f) * X_p(f) (matrix multiplication per frequency). We want W_new(f) * X_y(f) ≈ W_src(f) * X_p(f). Since X_p ≈ G(f) * X_y, we have W_new(f) * X_y ≈ W_src(f) * G(f) * X_y. So W_new(f) = W_src(f) * G(f) (matrix multiplication: for each output channel o, W_new[o,:] = sum_i W_src[o,i] * G[i,:]).
# Note: G is 3x3.

# 5. Compute source W_src(f) with correct DFT scaling.
# We'll place the kernel at top-left, take fft2. The cross-correlation operation in spatial domain corresponds to multiplication in frequency domain by conj(W_src(f))? Actually, cross-correlation of x with w (no flip) is: y[m] = sum_{i} x[i] w[i-m]? The network uses cross-correlation with stride, but for frequency analysis we assume full convolution. The output of cross-correlation is y = x * w(-). In frequency domain, Y(f) = X(f) * conj(W(f)) if W(f) = fft2(w) with w positioned at the origin. Since we zero-pad w at top-left, its FFT is W(f) = sum_{h,w} w[h,w] exp(-j 2pi (f_x h / H + f_y w / W)). The cross-correlation output for an input x (zero-padded) has DFT: Y(f) = X(f) * conj(W(f))? Let's check: cross-correlation y[h] = sum_i x[i] w[i-h]. If we define W'(f) as FFT of flipped w, then Y = X * W'. Flipped w is w[-h, -w]. The FFT of flipped w is conj(W(f))? Actually, if w is real, FFT of w[-h, -w] = conj(W(f)). So Y(f) = X(f) * conj(W(f)). So the effective transfer function is conj(W_src(f)). In our derivation, we want W_new such that conj(W_new(f)) * X_y = conj(W_src(f)) * X_p. So conj(W_new) = conj(W_src) * G? Wait: we want conj(W_new) * X_y = conj(W_src) * X_p = conj(W_src) * G * X_y. So conj(W_new) = conj(W_src) * G. Taking conjugate: W_new = W_src * conj(G). But G is real (since K_f is real and S_xx is real, and we add real lambda), so conj(G)=G. So W_new(f) = W_src(f) * G(f). This matches our earlier formula.
# So we can just use W_src(f) as the FFT of the kernel placed at top-left. Then the cross-correlation uses conj(W_src(f)), but since we're matching the outputs, the relationship is the same.

# 6. Compute W_src_f
W_src_f = np.zeros((32, 3, H, W_img), dtype=complex)
for o in range(32):
    for i in range(3):
        kernel = conv1_w_src[o, i, :, :]
        padded = np.zeros((H, W_img))
        padded[0:3, 0:5] = kernel
        W_src_f[o, i] = fft2(padded)

# 7. Find lambda such that norm of new conv1 equals norm of source conv1.
# We'll compute the spatial norm of W_new as sum_{o,i,h,w} w_new[o,i,h,w]^2 = (1/(H*W)) sum_f |W_new(f)|^2? Actually, by Parseval: sum |spatial|^2 = (1/(H*W)) sum_f |W_f|^2 for 2D? For numpy FFT, if X = fft2(x), then sum |x|^2 = (1/(H*W)) sum |X|^2. So norm_sq = (1/(H*W)) sum_f sum_o,i |W_new[o,i](f)|^2.
# We'll compute norm_sq for a given lambda.

def compute_norm_sq(lambda_val):
    G_f = np.zeros((H, W_img, 3, 3), dtype=complex)
    for fx in range(H):
        for fy in range(W_img):
            K_val = K_color * H_blur_2d[fx, fy]
            S_xx_mat = S_xx_f * np.eye(3)  # S_xx_f is scalar constant
            S_yy_mat = K_val @ S_xx_mat @ K_val.T + S_xx_f * np.eye(3)? Wait, noise: S_nn = noise_var_x * H*W_img? Actually, noise is white with variance noise_var_x per pixel, so S_nn(f) = noise_var_x * H * W_img. Let's define:
            S_nn_val = noise_var_x * H * W_img * np.eye(3)
            S_yy_mat = K_val @ S_xx_mat @ K_val.T + S_nn_val
            S_xy_mat = S_xx_mat @ K_val.T
            G_val = S_xy_mat @ np.linalg.inv(S_yy_mat + lambda_val * np.eye(3))
            G_f[fx, fy] = G_val
    
    # Compute W_new_f = W_src_f @ G^T (sum over i)
    W_new_f = np.zeros((32, 3, H, W_img), dtype=complex)
    for o in range(32):
        for j in range(3):
            for i in range(3):
                W_new_f[o, j] += W_src_f[o, i] * G_f[:, :, i, j]
    
    # Norm squared in spatial domain
    norm_sq = np.sum(np.abs(W_new_f)**2) / (H * W_img)  # sum over all o,i and frequencies, then /HW
    return norm_sq, G_f

# Binary search for lambda
target_norm_sq = norm_src_sq
print("Target norm_sq:", target_norm_sq)

# First, compute norm with lambda=0 (unregularized)
norm0, G_f0 = compute_norm_sq(0.0)
print("Norm with lambda=0:", norm0)

# Since norm0 is huge (from earlier we had weights up to 60, so norm0 >> target), we need to increase lambda.
# Let's find lambda that gives norm close to target.
low = 0.0
high = 1e6
for _ in range(30):
    mid = (low + high) / 2
    norm_mid, _ = compute_norm_sq(mid)
    if norm_mid > target_norm_sq:
        low = mid
    else:
        high = mid
    print(f"lambda={mid:.1f}, norm_sq={norm_mid:.4f}, target={target_norm_sq:.4f}")

lambda_opt = high
print("Optimal lambda:", lambda_opt)
norm_opt, G_f_opt = compute_norm_sq(lambda_opt)
print("Norm with optimal lambda:", norm_opt)
