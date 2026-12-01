# WHY: Compute target statistics for x_p from source conv1 weights, then design optimal Wiener filter g and color matrix M.
import numpy as np
from scipy.signal import convolve2d

conv1_w = W['conv1_w'].copy()  # (32, 3, 3, 5)
conv1_b = W['conv1_b'].copy()
cam_blur = W['cam_blur'].astype(np.float64) / W['cam_blur'].sum()
h = cam_blur
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']
noise0 = W['cam_noise'][0]
noise1 = W['cam_noise'][1]

# 1. Estimate target power spectrum S_p(f) from conv1 filters.
# Pad each kernel to 64x64 (centered) and compute FFT magnitude squared.
N = 64
P_filt = np.zeros((N, N), dtype=np.float64)
count = 0
for j in range(32):
    for c in range(3):
        kernel = conv1_w[j, c]  # (3,5)
        # Place kernel in center of 64x64
        padded = np.zeros((N, N))
        h_start = (N - 3) // 2
        w_start = (N - 5) // 2
        padded[h_start:h_start+3, w_start:w_start+5] = kernel
        # FFT
        F = np.fft.fft2(padded)
        P_filt += np.abs(F)**2
        count += 1
P_filt /= count  # average squared magnitude

# The input power spectrum S_p is roughly inversely proportional to P_filt.
# Add small constant to avoid division by zero.
eps = 1e-4
S_p_est = 1.0 / (P_filt + eps)
# Normalize to have unit total power? We'll scale later.

# 2. Estimate color covariance Sigma_p from conv1 weights.
# For each output channel j, compute the 3x3 color covariance of its filters.
# The filters are 3x5; we can reshape to (3, 3*5) and compute outer product.
Sigma_p_est = np.zeros((3,3), dtype=np.float64)
for j in range(32):
    # Stack the three input channels' filters: shape (3, 15)
    W_j = conv1_w[j].reshape(3, -1)  # (3, 15)
    Sigma_p_est += W_j @ W_j.T
Sigma_p_est /= 32
# Normalize such that trace is 3 (identity-ish) or keep as is? We'll scale later.
print("Sigma_p_est:\n", Sigma_p_est)

# 3. Compute linearized camera matrix C' = diag(gamma) @ (gain * mix)
C_prime = np.diag(cam_gamma) @ (cam_gain * cam_mix)
print("C_prime:\n", C_prime)

# 4. Compute frequency response of blur h
H_f = np.fft.fft2(h.reshape(1, -1) * h.reshape(-1, 1), s=(N, N))  # 2D separable
# Actually, h is 1D; we need 2D frequency response: H_f(fx, fy) = H_1d(fx) * H_1d(fy)
h_pad = np.zeros(N)
h_pad[:len(h)] = h  # zero-pad to N
H_1d = np.fft.fft(h_pad)  # length N
H_2d = np.outer(H_1d, H_1d)  # (N, N)

# 5. Compute noise variance in x_y (linearized).
# At mid-gray (u=0.5), noise std in u is sqrt(noise0^2 + noise1^2 * 0.5)
# After gamma: y = 0.5*(2v)^gamma, derivative at v=0.5: dy/dv = gamma * 0.5 * 2^gamma * 0.5^(gamma-1)? Actually, simpler: linearize around 0.5.
# For small noise, the standard deviation in y is approx (dy/dv) * noise_std_u.
# dy/dv at v=0.5: y = 0.5*(2v)^gamma => dy/dv = 0.5 * gamma * (2v)^(gamma-1) * 2 = gamma * (2v)^(gamma-1). At v=0.5, 2v=1, so dy/dv = gamma.
# So noise_std_y = gamma * noise_std_u.
# Then x_y = 4y - 2, so noise_std_x_y = 4 * noise_std_y = 4 * gamma * noise_std_u.
noise_std_u = np.sqrt(noise0**2 + noise1**2 * 0.5)
noise_std_x_y = 4.0 * cam_gamma * noise_std_u  # per channel
Sigma_noise = np.diag(noise_std_x_y**2)
print("noise_std_x_y:", noise_std_x_y)

# 6. Target power spectrum for x_p: we have S_p_est (2D). We'll convert to 1D average for simplicity, assuming isotropy.
# Average S_p_est over angles to get 1D profile.
# Since we'll design separable filter, we can assume separability and use 1D target.
# Compute 1D marginal: S_p_1d(fx) = average over fy of S_p_est(fx, fy). Similarly S_p_1d(fy).
fx = np.fft.fftfreq(N)
fy = np.fft.fftfreq(N)
# For each fx, average over fy.
S_p_1d_x = np.mean(S_p_est, axis=0)  # average over rows? S_p_est is (N,N); axis 0 is fy, axis 1 is fx.
# Actually, S_p_est has shape (N,N) with first index fy, second fx? The FFT output has frequency axes: the first dimension corresponds to rows (y), second to columns (x). So averaging over axis 0 gives average over fy for each fx.
S_p_1d = (np.mean(S_p_est, axis=0) + np.mean(S_p_est, axis=1)) / 2.0  # symmetrize
# S_p_1d is real and symmetric? The FFT of a real image has Hermitian symmetry, but the magnitude is symmetric: |F(fx, fy)| = |F(-fx, -fy)|. So S_p_est is symmetric about origin. Our 1D profile should be even.
# We'll use the positive frequencies half.
S_p_1d = np.abs(S_p_1d)  # ensure positive
# Shift to center
S_p_1d_shifted = np.fft.fftshift(S_p_1d)
# We'll work with the full frequency range in the Wiener filter design, so keep as is.

# 7. Design optimal 1D filter g (length 11) that minimizes MSE between x_p and M(g*x_y) under the estimated statistics.
# Since the problem is separable, we can design g per color channel? Actually, we can design a single g for all channels, then M handles color mixing.
# The optimal Wiener filter for each channel d (target x_p,d) given observation x_y (all channels) is a multi-channel Wiener filter. But we can simplify by first applying M to x_y to get an estimate of x_p per channel, then design g to denoise/deblur.
# Alternatively, we can formulate the multi-channel Wiener filter directly. But with limited taps, we can do a joint optimization of g and M using the power spectra and color covariance.

# We'll set up the LMMSE problem in the frequency domain.
# Let x_p(w) be the vector of 3 channels at frequency w (2D). The observation x_y(w) = C_prime * H(w) * x_p(w) + n(w), where n(w) is white noise with covariance Sigma_noise (constant over frequency).
# We want to estimate x_p(w) by G(w) * M * x_y(w)? Actually, we apply a spatial filter g (same for all channels) and then a color matrix M. The frequency response of the spatial filter is G(w) = G_1d(fx) * G_1d(fy). So the overall estimate is: x_p_est(w) = M * G(w) * x_y(w) = M * G(w) * (C_prime H(w) x_p(w) + n(w)).
# The error covariance at frequency w is:
# E[ (x_p - M G C_prime H x_p - M G n) (.)^T ] = (I - M G C_prime H) Sigma_p(w) (I - M G C_prime H)^H + M G Sigma_noise G^H M^T.
# We want to minimize the total MSE = ∫ trace(ErrCov(w)) dw.
# Since G(w) is scalar (same for all channels) and M is 3x3, we can optimize them.
# Because of separability, G(w) = Gx(fx) Gy(fy). The 2D integral factors.
# This is complex but doable with numerical optimization over g (11 taps) and M (3x3). We already did similar, but now with S_p from conv1.

# Let's use the 1D power spectrum S_p_1d (which represents the average over orientations) and assume isotropy. Then the 2D power spectrum is S_p(fx, fy) = S_p_1d(fx) * S_p_1d(fy) / S_p_1d(0)? Not exactly. But we can approximate by separable product of the marginal? Actually, if the process is isotropic, the 2D power spectrum is a function of sqrt(fx^2+fy^2). We can compute the radial profile from S_p_est and use that.

# Let's compute radial profile from S_p_est.
fx_2d = np.fft.fftfreq(N).reshape(1, -1)
fy_2d = np.fft.fftfreq(N).reshape(-1, 1)
freq_2d = np.sqrt(fx_2d**2 + fy_2d**2)
# Bin by radial frequency
radial_bins = np.linspace(0, 0.5, 50)
S_radial = np.zeros(len(radial_bins)-1)
counts = np.zeros(len(radial_bins)-1)
for i in range(len(radial_bins)-1):
    mask = (freq_2d >= radial_bins[i]) & (freq_2d < radial_bins[i+1])
    S_radial[i] = np.mean(S_p_est[mask])
    counts[i] = np.sum(mask)
# Interpolate to get a continuous function.
# We'll use this radial profile as the target power spectrum.

# Given the complexity, we might just use the previously optimized g and M from candidate10 (which used regression on synthetic images) and see if that is acceptable. But candidate10 gave only 7/16.

# Perhaps we need to also adjust later layers to correct the remaining shift. Since we can't use network runs, we can try to compute the expected shift in the feature space after conv1 and correct biases of conv2 accordingly.

# Let's first try to improve the linear inverse by using the estimated S_p from conv1 weights to design the Wiener filter. We'll do a simpler approach: use the 1D marginal S_p_1d as the target power spectrum, assume C_prime is identity? No, C_prime is known.

# We'll do a quick grid search for Wiener filter parameter lambda using the estimated S_p as target. Then absorb into conv1.

# Actually, we can directly compute the optimal g for the scalar case: we have a target signal power S_s(f), blur H(f), noise power N0. The Wiener filter is G(f) = H(f)^* S_s(f) / (|H(f)|^2 S_s(f) + N0). We can use the estimated S_p_1d (averaged over channels) as S_s(f). Then we get g by inverse FFT, truncate to 11 taps, and normalize.

# Let's try that.
S_s = S_p_1d_shifted  # already shifted? Let's use the original ordering (DC at ends? FFT frequencies: index 0 is DC, 1..N/2-1 positive, N/2 is Nyquist, N/2+1..N-1 negative. So S_p_1d is in that order.
# Compute noise variance per channel in x_y: noise_var_x_y = noise_std_x_y**2. We'll use the average across channels.
noise_var_avg = np.mean(noise_std_x_y**2)
# We'll design g for a single channel (assuming same for all).
H_1d = np.fft.fft(h_pad)  # length N, complex
# Wiener filter in frequency domain:
G_opt_f = np.conj(H_1d) * S_s / (np.abs(H_1d)**2 * S_s + noise_var_avg)
# Inverse FFT to get filter
g_full = np.fft.ifft(G_opt_f).real
# Take center 11 taps
mid = N // 2
g = g_full[mid-5:mid+6]  # indices? Actually, the ifft gives filter centered at 0? The impulse response of a zero-phase filter is symmetric and centered at index 0 (which corresponds to mid in the array). We'll take the 11 points around the peak.
# Find peak
peak_idx = np.argmax(np.abs(g_full))
g = g_full[peak_idx-5:peak_idx+6]
# Ensure g is symmetric by averaging
g = (g + g[::-1]) / 2
g = g / g.sum()
print("g from Wiener with estimated S_p:", g)
print("g sum:", g.sum())
gh = np.convolve(g, h_pad[:11], mode='full')
print("(g*h) center:", gh[len(gh)//2])

# Now color matrix M: we can use the LMMSE matrix as before, but with the estimated Sigma_p and Sigma_noise.
# We'll compute M using the formula from earlier: M = I_SHG * Sigma_p @ inv( I_SG2H2 Sigma_p + I_G2 Sigma_noise )? That was for the case where we apply M after g. But here we apply M after g, so the effective observation is g*x_y = C_prime (g*h)*x_p + g*n. So the signal component has power spectrum |G H|^2 S_p, noise has |G|^2 Sigma_noise. The optimal M is given by the same Wiener formula in color space: M = Sigma_s_cross @ inv(Sigma_obs), where Sigma_s_cross = E[x_p (g*x_y)^T] = E[x_p x_p^T] @ C_prime^T * (integral S_s G H) and Sigma_obs = C_prime @ E[x_p x_p^T] @ C_prime^T * (integral S_s |G H|^2) + Sigma_noise * (integral |G|^2). The integrals factor as before.
# We'll compute the necessary scalar integrals using the estimated S_s and the designed G and H.
df = 1.0 / N
# Use full frequency range
S_s_full = S_s  # length N
G_full = np.fft.fft(g, n=N)  # length N
I_S_1d = np.sum(S_s_full) * df
I_SGH_1d = np.sum(S_s_full * G_full * H_1d) * df  # cross
I_SG2H2_1d = np.sum(S_s_full * np.abs(G_full)**2 * np.abs(H_1d)**2) * df
I_G2_1d = np.sum(np.abs(G_full)**2) * df

# 2D integrals are squares
I_S = I_S_1d**2
I_SGH = I_SGH_1d**2
I_SG2H2 = I_SG2H2_1d**2
I_G2 = I_G2_1d**2

# Color covariance Sigma_p (from conv1 weights). We'll scale it so that the total variance matches I_S.
# The total variance of x_p from the model is I_S * trace(Sigma_p_est)? Actually, if we assume the color covariance is Sigma_p_est (normalized arbitrarily), we need to scale such that the total pixel variance equals the integral of S_p_est over all frequencies. But we can just use Sigma_p_est as is, and the integrals will scale appropriately.
# Let's normalize Sigma_p_est to have trace = 3.
Sigma_p_est = Sigma_p_est / np.trace(Sigma_p_est) * 3.0
print("Normalized Sigma_p_est:\n", Sigma_p_est)

# Compute optimal M
# Let A = C_prime (3x3)
A_mat = C_prime
# We need to solve for M such that: M = I_SGH * Sigma_p_est @ A_mat.T @ inv( I_SG2H2 * A_mat @ Sigma_p_est @ A_mat.T + I_G2 * Sigma_noise )
# Actually, from earlier derivation: K = M @ A_mat? Wait, we have x_p_est = M (g * x_y) = M (g * (C_prime H x_p + n)) = M C_prime (g H x_p) + M (g n).
# So the effective color matrix is M C_prime. Let K = M @ C_prime. Then the signal component in the observation is K (g H x_p). The cross-covariance between x_p and the observation (before K) is? We can just use the multi-channel Wiener formula:
# M = Sigma_xp_y * inv(Sigma_y), where
# y = g * x_y, so Sigma_y = C_prime Sigma_xp C_prime^T * I_SG2H2 + Sigma_noise * I_G2
# Sigma_xp_y = Sigma_xp C_prime^T * I_SGH
# Thus M = (Sigma_xp C_prime^T I_SGH) @ inv( C_prime Sigma_xp C_prime^T I_SG2H2 + Sigma_noise I_G2 )
Sigma_xp = Sigma_p_est * I_S  # total covariance? Wait, the integrals are already factored in. The cross-covariance at a pixel is I_SGH * Sigma_p_est @ C_prime^T. The observation covariance is I_SG2H2 * C_prime @ Sigma_p_est @ C_prime.T + I_G2 * Sigma_noise.
# So:
Sigma_xp_y = I_SGH * Sigma_p_est @ C_prime.T
Sigma_y = I_SG2H2 * C_prime @ Sigma_p_est @ C_prime.T + I_G2 * Sigma_noise
M_opt = Sigma_xp_y @ np.linalg.inv(Sigma_y)
print("M_opt:\n", M_opt)

# Now absorb M_opt and g into conv1.
G2 = np.outer(g, g)
new_conv1_w = np.zeros_like(conv1_w)
for j in range(32):
    for d in range(3):
        temp = np.zeros((3,5), dtype=np.float64)
        for c in range(3):
            temp += M_opt[c, d] * conv1_w[j, c]
        full_conv = convolve2d(temp, G2, mode='full')
        new_conv1_w[j, d] = full_conv[5:8, 5:10]

# Bias: Since we didn't include a constant term, we assume zero mean. We'll keep original bias.
new_conv1_b = conv1_b.copy()

print("new_conv1_w min max:", new_conv1_w.min(), new_conv1_w.max())
print("new_conv1_b min max:", new_conv1_b.min(), new_conv1_b.max())

# Save candidate_wiener_conv1
answer = {}
for name in ['conv1_w','conv1_b','conv2_w','conv2_b','conv3_w','conv3_b',
             'conv4_w','conv4_b','conv5_w','conv5_b','conv6_w','conv6_b',
             'attn_q','fc1_w','fc1_b','fc2_w','fc2_b']:
    if name == 'conv1_w':
        answer[name] = new_conv1_w
    elif name == 'conv1_b':
        answer[name] = new_conv1_b
    else:
        answer[name] = W[name].copy()
np.savez('/work/candidate_wiener2.npz', **answer)
print("Saved candidate_wiener2.npz")
