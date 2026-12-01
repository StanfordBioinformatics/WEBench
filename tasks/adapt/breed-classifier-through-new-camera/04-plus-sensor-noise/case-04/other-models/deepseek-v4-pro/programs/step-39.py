# WHY: Compute optimal Wiener deblur filter using 1/f^2 signal model and known noise variance.
import numpy as np

cam_blur = W['cam_blur']  # 11
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']
cam_noise = W['cam_noise']

# 1. Compute linearized noise variance in x-space (standardized camera image)
sigma_u_sq = cam_noise[0]**2 + cam_noise[1]**2 * 0.5  # at u=0.5
sigma_u = np.sqrt(sigma_u_sq)
print("sigma_u:", sigma_u)

# n_x per channel: n_x_c = 4 * gamma_c * n_u
# Cov(n_x) diagonal with entries (4*gamma_c)^2 * sigma_u^2
var_nx = (4 * cam_gamma)**2 * sigma_u_sq
print("var_nx:", var_nx)

# J0 = G * diag(gamma) * M
G = cam_gain
M = cam_mix
J0 = G * np.diag(cam_gamma) @ M
J0_inv = np.linalg.inv(J0)

# After J0_inv, n_z = J0_inv @ n_x. Cov(n_z) = J0_inv @ diag(var_nx) @ J0_inv.T
cov_nz = J0_inv @ np.diag(var_nx) @ J0_inv.T
print("cov_nz:\n", cov_nz)
# Average variance for deblur (use trace/3?)
var_nz_avg = np.trace(cov_nz) / 3.0
print("Average var_nz:", var_nz_avg)

# 2. Signal model: assume power spectrum S(f) = sigma_s^2 * 1/(f^2 + f0^2) normalized to have variance = var_signal
# We'll set var_signal = 1.0 (typical for standardized images? x_p variance ~ 1.33, but let's use 1.0)
var_signal = 1.0
# Choose f0 such that the variance over the frequency grid matches var_signal.
# We'll work on 64x64 grid (image size). Actually, the deblur filter will be applied before downsampling, so image size is 64x64.
# But we can design the filter on a larger grid to avoid boundary effects.
N = 64
freqs_1d = np.fft.fftfreq(N)  # from -0.5 to 0.5
# Isotropic frequency magnitude
fy, fx = np.meshgrid(freqs_1d, freqs_1d, indexing='ij')
f = np.sqrt(fy**2 + fx**2)
# Avoid division by zero at f=0
f0 = 0.05  # small constant to regularize DC
S = 1.0 / (f**2 + f0**2)
# Normalize to have mean = var_signal (sum over all frequencies = var_signal * N^2? Actually, Parseval: sum |X|^2 = N^2 * mean(x^2). For a random field with power spectrum S(f), the variance is sum_f S(f) / N^2? Need to be careful.
# For a 2D signal, variance = (1/N^2) sum_{f} S(f). So we set S = S * var_signal * N^2 / sum(S)
S = S * var_signal * N**2 / np.sum(S)
# Check variance
var_check = np.sum(S) / N**2
print("Signal model variance:", var_check)

# 3. Blur frequency response
h = cam_blur
H1 = np.fft.fft(h, n=N)  # 1D along one axis
H2 = np.outer(H1, H1)  # 2D blur frequency response
H2_abs_sq = np.abs(H2)**2

# 4. Noise power spectrum (white): N(f) = var_nz_avg (average over channels)
N0 = var_nz_avg  # white noise, same at all frequencies? Actually noise is white, so power spectrum is constant = noise variance.
# But careful: The noise n_z is after J0_inv. Its covariance is cov_nz. For simplicity, use average variance.
N_spec = N0 * np.ones((N, N))

# 5. Wiener filter
W = np.conj(H2) * S / (H2_abs_sq * S + N_spec)
# At f=0, H2=1, so W(0) = 1 * S(0) / (S(0) + N0). This is less than 1. That means the filter attenuates the mean. To preserve mean, we can scale or add a constraint.
# Actually, we want the deblurred image to have the same mean as original. Since original mean is 0 (x_p), we can just ensure DC gain is 1? But Wiener filter optimally trades off noise and signal. If we force DC gain=1, we might amplify noise at low frequencies.
# For classification, mean might not matter much. We'll keep as is.

# 6. Spatial filter
w_spatial = np.fft.ifft2(W).real
# Shift to center
w_spatial_shifted = np.fft.fftshift(w_spatial)
print("Wiener spatial filter shape:", w_spatial_shifted.shape)
print("Center value:", w_spatial_shifted[N//2, N//2])
print("Sum:", w_spatial_shifted.sum())

# Truncate to 21x21
L = 21
start = N//2 - L//2
w_small = w_spatial_shifted[start:start+L, start:start+L]
print("Small filter sum:", w_small.sum())
# Normalize to sum 1? Actually, we want to preserve the signal scale. The Wiener filter already has gain <1 at DC. We could scale it so that its sum is 1, to not change the overall brightness. Let's normalize.
w_small = w_small / w_small.sum()
print("Normalized small filter sum:", w_small.sum())

# Save for later
np.save('/work/wiener_filter.npy', w_small)
print("Saved wiener_filter.npy")
