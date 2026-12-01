# WHY: Implement analytic LMMSE inverse camera without using any sample images.
# Use conv1 filters to estimate input power spectrum and color covariance.
# Derive optimal deblur filter g, color matrix M, and bias c, then absorb into conv1.
import numpy as np
from scipy.signal import convolve2d

# Load source weights
conv1_w = W['conv1_w'].copy()  # (32,3,3,5)
conv1_b = W['conv1_b'].copy()
conv2_w = W['conv2_w'].copy()
conv2_b = W['conv2_b'].copy()
conv3_w = W['conv3_w'].copy()
conv3_b = W['conv3_b'].copy()
conv4_w = W['conv4_w'].copy()
conv4_b = W['conv4_b'].copy()
conv5_w = W['conv5_w'].copy()
conv5_b = W['conv5_b'].copy()
conv6_w = W['conv6_w'].copy()
conv6_b = W['conv6_b'].copy()
attn_q = W['attn_q'].copy()
fc1_w = W['fc1_w'].copy()
fc1_b = W['fc1_b'].copy()
fc2_w = W['fc2_w'].copy()
fc2_b = W['fc2_b'].copy()

# Camera parameters
cam_blur = W['cam_blur'].astype(np.float64) / W['cam_blur'].sum()
h = cam_blur  # length 11
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']
noise0 = W['cam_noise'][0]
noise1 = W['cam_noise'][1]

# 1. Estimate input power spectrum S_p from conv1 filters
N_fft = 64
P_filt = np.zeros((N_fft, N_fft), dtype=np.float64)
count = 0
for j in range(32):
    for c in range(3):
        kernel = conv1_w[j, c]  # (3,5)
        # place kernel centered in 64x64
        padded = np.zeros((N_fft, N_fft))
        h_start = (N_fft - 3) // 2
        w_start = (N_fft - 5) // 2
        padded[h_start:h_start+3, w_start:w_start+5] = kernel
        F = np.fft.fft2(padded)
        P_filt += np.abs(F)**2
        count += 1
P_filt /= count  # average squared magnitude

# Convert to 1D isotropic power spectrum by radial averaging
fx = np.fft.fftfreq(N_fft).reshape(1, -1)
fy = np.fft.fftfreq(N_fft).reshape(-1, 1)
freq_2d = np.sqrt(fx**2 + fy**2)
# We'll use the full 2D array for Wiener filter design later, but for 1D we need marginal.
# For separable filter design, we can compute the 1D marginal power spectrum.
S_p_1d = (np.mean(P_filt, axis=0) + np.mean(P_filt, axis=1)) / 2.0  # average over angles
# S_p_1d is the average squared magnitude of filters at each frequency.
# The input power spectrum S_x(f) should be inversely related to P_filt.
# We'll set S_x(f) = 1 / (S_p_1d + eps) and normalize.
eps = 1e-4
S_x_1d = 1.0 / (S_p_1d + eps)
# Normalize to have unit total power (integral = 1) for convenience.
df = 1.0 / N_fft
total_power = np.sum(S_x_1d) * df
S_x_1d = S_x_1d / total_power  # now integral over [-0.5,0.5] is 1

# 2. Estimate color covariance Sigma_p from conv1 filters
# Each filter j has weights for 3 input channels. Compute the 3x3 Gram matrix.
Sigma_p = np.zeros((3,3), dtype=np.float64)
for j in range(32):
    W_j = conv1_w[j].reshape(3, -1)  # (3, 15)
    Sigma_p += W_j @ W_j.T
Sigma_p /= 32
# Normalize trace to 3 (identity scale)
trace_Sigma = np.trace(Sigma_p)
Sigma_p = Sigma_p * (3.0 / trace_Sigma)

# 3. Linearized camera model
# Forward: x_y = C * (h * x_p) + n, with n ~ N(0, Sigma_n)
# C = diag(gamma) @ (gain * mix)
C_mat = np.diag(cam_gamma) @ (cam_gain * cam_mix)
# Noise covariance in x_y
noise_var_u = noise0**2 + noise1**2 * 0.5  # at u=0.5
noise_std_x_y = 4.0 * cam_gamma * np.sqrt(noise_var_u)
Sigma_n = np.diag(noise_std_x_y**2)

# 4. Compute frequency responses
h_pad = np.zeros(N_fft)
h_pad[:len(h)] = h
H_1d = np.fft.fft(h_pad)  # length N_fft

# 5. Design Wiener deblur filter g (11 taps)
# Use signal power S_x_1d and noise power averaged over channels.
noise_var_avg = np.mean(noise_std_x_y**2)
# Wiener filter in frequency domain: G(f) = H*(f) S_x(f) / (|H(f)|^2 S_x(f) + noise_var_avg)
# Note: noise is white, so its power spectrum is constant = noise_var_avg.
# The signal power spectrum is S_x_1d (which is the average over channels of the power spectrum of x_p).
# Since we apply same filter to all channels, we use the average.
G_1d = np.conj(H_1d) * S_x_1d / (np.abs(H_1d)**2 * S_x_1d + noise_var_avg)
g_full = np.fft.ifft(G_1d).real
# The impulse response is symmetric; take the 11 central taps around the peak.
peak_idx = np.argmax(np.abs(g_full))
# Ensure peak is within bounds
if peak_idx < 5:
    peak_idx = 5
if peak_idx > N_fft - 6:
    peak_idx = N_fft - 6
g = g_full[peak_idx-5:peak_idx+6]
# Enforce symmetry
g = (g + g[::-1]) / 2
# Normalize sum to 1 to preserve constant signals
g = g / g.sum()
print("g sum:", g.sum())
print("g:", g)

# Compute frequency response of g
g_pad = np.zeros(N_fft)
g_pad[:len(g)] = g  # zero-pad to N_fft (g is length 11, centered? We need to shift to center for FFT.)
# Actually, for FFT, the filter should be centered at index 0 (i.e., the first element corresponds to tap at 0? No, FFT assumes periodic; we need to shift the filter so that its center is at index 0. We'll use np.fft.fft with proper shift.
# Instead, we can directly compute the frequency response of g by taking FFT of g padded to N_fft with the center at index 0. The standard way: g_centered = np.zeros(N_fft); g_centered[:len(g)] = g; g_centered = np.roll(g_centered, - (len(g)//2)). Then FFT.
g_centered = np.zeros(N_fft)
g_centered[:len(g)] = g
g_centered = np.roll(g_centered, - (len(g)//2))  # center at index 0
G_1d_full = np.fft.fft(g_centered)

# 6. Compute integrals for LMMSE color matrix
# We need:
# I_S = ∫ S_x(f) df  (total power of x_p per channel? Actually, the total variance of x_p is I_S * Sigma_p? Wait, our S_x_1d is normalized to integral 1. But the actual variance of x_p is unknown; the network may have been trained with standardized inputs with variance around 1.33. However, the scale of Sigma_p is normalized to trace 3. The absolute scale doesn't matter for the optimal M because M will scale accordingly? Actually, the Wiener filter formula uses the ratio of signal to noise. The absolute scale of S_x matters relative to noise variance. Our S_x_1d is normalized to 1. But the true signal variance is not 1; we need to scale S_x to match the actual variance of x_p. What is the actual variance? We can estimate it from the conv1 filters: if the network was trained with batch norm, the output variance of conv1 might be 1. But we don't know. However, the ratio of signal to noise in the frequency domain depends on the actual power. We can estimate the actual variance of x_p from the fact that the input images are standardized from [0,1] with x = (v-0.5)/0.25, so the range is [-2,2]. If the photographs are roughly uniformly distributed, the variance is (4^2)/12 = 16/12 = 1.333. That's a reasonable assumption. So we should scale S_x_1d to have integral = var_x = 1.333.
var_x = 1.333
S_x_1d_scaled = S_x_1d * var_x  # now integral over full freq = var_x

# Recompute G_1d with scaled S_x
G_1d_scaled = np.conj(H_1d) * S_x_1d_scaled / (np.abs(H_1d)**2 * S_x_1d_scaled + noise_var_avg)
g_full_scaled = np.fft.ifft(G_1d_scaled).real
peak_idx = np.argmax(np.abs(g_full_scaled))
if peak_idx < 5: peak_idx = 5
if peak_idx > N_fft - 6: peak_idx = N_fft - 6
g_scaled = g_full_scaled[peak_idx-5:peak_idx+6]
g_scaled = (g_scaled + g_scaled[::-1]) / 2
g_scaled = g_scaled / g_scaled.sum()
g = g_scaled
print("g scaled sum:", g.sum())

# Recompute frequency response of g
g_centered = np.zeros(N_fft)
g_centered[:len(g)] = g
g_centered = np.roll(g_centered, - (len(g)//2))
G_1d = np.fft.fft(g_centered)

# Now compute the integrals over full frequency range.
# Use the full 64-point frequency grid, which covers [-0.5, 0.5] (with df = 1/64).
# The integral of a function A(f) is sum(A) * df.
# For separable 2D, the integral of A(fx)B(fy) is (sum A * df) * (sum B * df).
# We'll compute 1D integrals and then square them for 2D.

# 1D integrals:
I_S_1d = np.sum(S_x_1d_scaled) * df  # this equals var_x
I_SH_1d = np.sum(S_x_1d_scaled * H_1d) * df  # cross between signal and blurred signal? Wait, we need I_SGH = ∫ S_x(f) G(f) H(f) df? Actually, the observation after blur is H(f) * x_p. Then after filter g, the signal component is G(f) H(f) x_p. The cross-covariance between x_p and the filtered observation is ∫ S_x(f) G(f) H(f) df. So I_SGH_1d = sum( S_x_1d_scaled * G_1d * H_1d ) * df.
I_SG2H2_1d = np.sum(S_x_1d_scaled * np.abs(G_1d * H_1d)**2) * df
I_G2_1d = np.sum(np.abs(G_1d)**2) * df

# The 2D integrals are squares because of separability.
I_S = I_S_1d**2
I_SGH = I_SGH_1d**2
I_SG2H2 = I_SG2H2_1d**2
I_G2 = I_G2_1d**2

print("I_S:", I_S, "I_SGH:", I_SGH, "I_SG2H2:", I_SG2H2, "I_G2:", I_G2)

# 7. Optimal color matrix M
# Model: x_y = C_mat (h * x_p) + n
# After filter g: y_g = g * x_y = C_mat (g * h * x_p) + (g * n)
# Estimate x_p_hat = M * y_g
# Error covariance: E[(x_p - M y_g)(x_p - M y_g)^T] 
# = Sigma_x - M C_mat Sigma_x (g h) - (g h) Sigma_x C_mat^T M^T + M C_mat Sigma_x (g h)^2 C_mat^T M^T + M Sigma_n_g M^T
# where Sigma_x (g h) denotes cross-covariance, etc.
# Using the integrals:
# Sigma_x = I_S * Sigma_p (total covariance of x_p at a pixel)
# Cross-cov: E[x_p (g*h*x_p)^T] = I_SGH * Sigma_p
# Auto-cov of signal: E[(g*h*x_p)(g*h*x_p)^T] = I_SG2H2 * Sigma_p
# Noise after g: covariance = I_G2 * Sigma_n
# So:
# Sigma_xp_yg = I_SGH * Sigma_p @ C_mat^T
# Sigma_yg = I_SG2H2 * C_mat @ Sigma_p @ C_mat^T + I_G2 * Sigma_n
# M_opt = Sigma_xp_yg @ inv(Sigma_yg)

Sigma_xp_yg = I_SGH * Sigma_p @ C_mat.T
Sigma_yg = I_SG2H2 * C_mat @ Sigma_p @ C_mat.T + I_G2 * Sigma_n
# Regularize if needed
try:
    M_opt = Sigma_xp_yg @ np.linalg.inv(Sigma_yg)
except np.linalg.LinAlgError:
    M_opt = Sigma_xp_yg @ np.linalg.pinv(Sigma_yg)
print("M_opt:\n", M_opt)

# 8. Compute bias c from mean(x_y) under uniform p model.
# Compute mean of x_y analytically.
# Assume p ~ Uniform[0,1] per channel, independent. Then b = p (blur doesn't change mean).
# u = 0.5 + A_mat (b - 0.5), with A_mat = cam_gain * cam_mix.
# Since b is uniform, u is linearly transformed uniform; its mean is 0.5.
# Noise is zero-mean, so mean(v) = 0.5 (ignoring clipping; clipping is symmetric? Since u is within [0,1] by construction, clipping of v = u + noise may not be symmetric if noise pushes out of bounds. However, the noise is small, so we approximate mean(v) ≈ 0.5.
# y = 0.5 * (2v)^gamma. For a random variable v with mean 0.5, the expected value of y is not exactly 0.5 due to non-linearity.
# We can compute E[y] using Taylor expansion around 0.5.
# E[y] ≈ 0.5 + 0.5 * gamma * (gamma - 1) * Var(v) / 0.5^2? Let's derive correctly:
# y = f(v) = 0.5 * (2v)^gamma.
# f(0.5) = 0.5.
# f'(0.5) = gamma.
# f''(0.5) = 2 * gamma * (gamma - 1).
# Taylor: E[y] ≈ 0.5 + 0.5 * f''(0.5) * Var(v) = 0.5 + gamma * (gamma - 1) * Var(v).
# Var(v) = Var(u) + noise_var.
# Var(u) = A_mat @ Cov(b) @ A_mat^T. Since b has Cov = (1/12) I (independent channels, variance 1/12 for uniform [0,1]).
Cov_b = np.eye(3) / 12.0
A_mat = cam_gain * cam_mix
Cov_u = A_mat @ Cov_b @ A_mat.T
Var_u = np.diag(Cov_u)  # per channel
noise_var_v = noise0**2 + noise1**2 * 0.5  # at u=0.5
Var_v = Var_u + noise_var_v
# E[y] per channel
E_y = 0.5 + cam_gamma * (cam_gamma - 1.0) * Var_v
# mean of x_y = 4*E_y - 2
mean_x_y = 4.0 * E_y - 2.0
print("mean_x_y:", mean_x_y)

# Optimal bias in estimator: x_p_hat = M_opt * (g * x_y) + c
# We want E[x_p_hat] = E[x_p] = 0.
# E[x_p_hat] = M_opt * (g * E[x_y]) + c = M_opt * mean_x_y + c (since g * constant = constant * sum(g) = constant if sum(g)=1).
# So c = - M_opt @ mean_x_y
c = - M_opt @ mean_x_y
print("c:", c)

# 9. Absorb into conv1
# new_conv1_w[j,d] = sum_c M_opt[c,d] * (g * old_conv1_w[j,c])
# new_conv1_b[j] = old_conv1_b[j] + sum_c old_conv1_w[j,c] * c[c] (since x_p_hat = M(g*x_y) + c, so the extra term in the linear output is sum_c (old_conv1_w[j,c] * c[c]), where * denotes convolution with constant c, which equals c[c] * sum_{u,v} old_conv1_w[j,c,u,v]).
G2 = np.outer(g, g)
new_conv1_w = np.zeros_like(conv1_w)
for j in range(32):
    for d in range(3):
        temp = np.zeros((3,5), dtype=np.float64)
        for ch in range(3):
            temp += M_opt[ch, d] * conv1_w[j, ch]
        full_conv = convolve2d(temp, G2, mode='full')  # (13,15)
        new_conv1_w[j, d] = full_conv[5:8, 5:10]

new_conv1_b = conv1_b.copy()
for j in range(32):
    extra = 0.0
    for ch in range(3):
        extra += c[ch] * np.sum(conv1_w[j, ch])
    new_conv1_b[j] += extra

print("new_conv1_w min max:", new_conv1_w.min(), new_conv1_w.max())
print("new_conv1_b min max:", new_conv1_b.min(), new_conv1_b.max())

# Check magnitude
assert np.all(np.abs(new_conv1_w) < 1e6)
assert np.all(np.abs(new_conv1_b) < 1e6)

# Save candidate_analytic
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
np.savez('/work/candidate_analytic.npz', **answer)
print("Saved candidate_analytic.npz")
