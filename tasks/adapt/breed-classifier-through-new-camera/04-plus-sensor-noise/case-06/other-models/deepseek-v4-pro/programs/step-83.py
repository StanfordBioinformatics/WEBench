# WHY: Design optimal linear inverse camera using standard 1/f^2 power spectrum and estimated color covariance,
# then adjust conv2_bias to correct mean shift at conv2 pre-activation.
import numpy as np
from scipy.signal import convolve2d

# Load source weights
conv1_w = W['conv1_w'].copy()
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

# 1. Standard 1/f^2 power spectrum
N_fft = 64
freqs = np.fft.fftfreq(N_fft)
df = 1.0 / N_fft
f0 = 0.05
S_x_1d = 1.0 / (freqs**2 + f0**2)
# Normalize to total variance var_x = 1.333
var_x_target = 1.333
total_power = np.sum(S_x_1d) * df
S_x_1d = S_x_1d * (var_x_target / total_power)

# 2. Estimate color covariance Sigma_p from conv1 filters (as before)
Sigma_p = np.zeros((3,3), dtype=np.float64)
for j in range(32):
    W_j = conv1_w[j].reshape(3, -1)
    Sigma_p += W_j @ W_j.T
Sigma_p /= 32
trace_Sigma = np.trace(Sigma_p)
Sigma_p = Sigma_p * (3.0 / trace_Sigma)  # normalize trace to 3

# 3. Linearized camera model
C_mat = np.diag(cam_gamma) @ (cam_gain * cam_mix)
noise_var_u = noise0**2 + noise1**2 * 0.5
noise_std_x_y = 4.0 * cam_gamma * np.sqrt(noise_var_u)
Sigma_n = np.diag(noise_std_x_y**2)
noise_var_avg = np.mean(noise_std_x_y**2)

# 4. Frequency response of blur
h_pad = np.zeros(N_fft)
h_pad[:len(h)] = h
H_1d = np.fft.fft(h_pad).real  # symmetric real

# 5. Design Wiener deblur filter g (11 taps) using LMMSE with scalar signal/noise ratio
# We'll treat the color mixing later. For now, design a filter that works on a single channel (average).
# The optimal g minimizes MSE for a scalar channel, then we apply color matrix M.
# Use average signal power and average noise.
G_1d = H_1d * S_x_1d / (H_1d**2 * S_x_1d + noise_var_avg)
g_full = np.fft.ifft(G_1d).real
peak_idx = np.argmax(np.abs(g_full))
if peak_idx < 5: peak_idx = 5
if peak_idx > N_fft - 6: peak_idx = N_fft - 6
g = g_full[peak_idx-5:peak_idx+6]
g = (g + g[::-1]) / 2
g = g / g.sum()
print("g sum:", g.sum())
print("g:", g)

# Compute frequency response of g (centered at 0)
g_centered = np.zeros(N_fft)
g_centered[:len(g)] = g
g_centered = np.roll(g_centered, - (len(g)//2))
G_1d_full = np.fft.fft(g_centered).real

# 6. Compute integrals
I_S_1d = np.sum(S_x_1d) * df  # = var_x_target
I_SGH_1d = np.sum(S_x_1d * G_1d_full * H_1d) * df
I_SG2H2_1d = np.sum(S_x_1d * (G_1d_full * H_1d)**2) * df
I_G2_1d = np.sum(G_1d_full**2) * df

I_S = I_S_1d**2
I_SGH = I_SGH_1d**2
I_SG2H2 = I_SG2H2_1d**2
I_G2 = I_G2_1d**2

print("I_S:", I_S, "I_SGH:", I_SGH, "I_SG2H2:", I_SG2H2, "I_G2:", I_G2)

# 7. Optimal color matrix M
Sigma_xp_yg = I_SGH * Sigma_p @ C_mat.T
Sigma_yg = I_SG2H2 * C_mat @ Sigma_p @ C_mat.T + I_G2 * Sigma_n
try:
    M_opt = Sigma_xp_yg @ np.linalg.inv(Sigma_yg)
except np.linalg.LinAlgError:
    M_opt = Sigma_xp_yg @ np.linalg.pinv(Sigma_yg)
print("M_opt:\n", M_opt)

# 8. Bias c for zero mean
# Compute expected x_y under uniform p
Cov_b = np.eye(3) / 12.0
A_mat = cam_gain * cam_mix
Cov_u = A_mat @ Cov_b @ A_mat.T
Var_u = np.diag(Cov_u)
Var_v = Var_u + noise_var_u
E_y = 0.5 + cam_gamma * (cam_gamma - 1.0) * Var_v
mean_x_y = 4.0 * E_y - 2.0
c = - M_opt @ mean_x_y
print("mean_x_y:", mean_x_y)
print("c:", c)

# 9. Absorb into conv1
G2 = np.outer(g, g)
new_conv1_w = np.zeros_like(conv1_w)
for j in range(32):
    for d in range(3):
        temp = np.zeros((3,5), dtype=np.float64)
        for ch in range(3):
            temp += M_opt[ch, d] * conv1_w[j, ch]
        full_conv = convolve2d(temp, G2, mode='full')
        new_conv1_w[j, d] = full_conv[5:8, 5:10]

new_conv1_b = conv1_b.copy()
for j in range(32):
    extra = 0.0
    for ch in range(3):
        extra += c[ch] * np.sum(conv1_w[j, ch])
    new_conv1_b[j] += extra

print("new_conv1_w min max:", new_conv1_w.min(), new_conv1_w.max())
print("new_conv1_b min max:", new_conv1_b.min(), new_conv1_b.max())

# 10. Compute mean shift at conv1 output and adjust conv2_b
# Under D_orig (original distribution): x_orig ~ N(0, Sigma_x_orig) with Sigma_x_orig = var_x_target * (Sigma_p / trace_Sigma_p * 3?) Actually, we need the per-pixel covariance.
# We assume spatial white with variance per channel given by diagonal of Sigma_x_orig.
# Let's define Sigma_x_orig = (var_x_target * 3 / trace_Sigma_p) * Sigma_p? But trace_Sigma_p=3, so just var_x_target * Sigma_p? Wait, trace of Sigma_p is 3, so diagonal entries sum to 3. We want each channel variance = var_x_target = 1.333, so total trace = 4.0. So we scale Sigma_p by 4/3 = 1.333. So Sigma_x_orig = 1.333 * Sigma_p.
Sigma_x_orig = 1.333 * Sigma_p  # per-pixel covariance

# Under D_cam (after linear inverse): x_hat ~ N(0, Sigma_hat)
# Compute Sigma_hat
# The signal part: x_hat = M C (g * h * x_p) + M (g * n)
# Since x_p is white with covariance Sigma_x_orig, (g*h*x_p) has covariance per channel = (sum (g*h)^2)^2 * Sigma_x_orig? Wait, separable filter: the variance of the 2D convolution of white noise with separable filter F2 = outer(f, f) is ||F2||_F^2 * var = (||f||^2)^2 * var. Here f = g*h (1D). So spatial factor = (sum((g*h)**2)**2). Let's compute:
gh = np.convolve(g, h, mode='full')  # length 21? Actually, g length 11, h length 11, full conv length 21.
# But we need the effective filter after applying g to the image. The image is 64x64; the convolution is same with reflect padding. The stationary variance after filtering is approximately the sum of squares of the equivalent filter normalized by something? For a stationary process, the variance of the output is the integral of the power spectrum times the filter's squared frequency response. That's exactly I_SG2H2_1d**2 for the signal part? Actually, if the input is white with variance var_x, the output variance is var_x * (sum of squared filter taps). The 2D filter taps are G2 = outer(g*h, g*h)? Wait, the operation is: first apply g to y, then apply M. y is the camera image, which is C*(h*x_p) + n. So the signal part after g is C*(g*h*x_p). Since x_p is white, the variance of (g*h*x_p) per channel is var_x * (sum_{u,v} (g*h)[u]^2)**2? Actually, the 2D convolution of white noise with separable filter (g*h) gives output variance = var_x * (sum (g*h)^2)^2. Let's denote L2_g2 = np.sum(gh**2) for the 1D filter gh. Then spatial factor = L2_g2**4? No: the 2D filter is outer(gh, gh). Its squared L2 norm is (sum gh^2)^2. So the variance is var_x * (sum gh^2)^2.
L2_gh = np.sum(gh**2)
var_spatial_signal = var_x_target * (L2_gh**2)
# So Cov(g*h*x_p) = var_spatial_signal * I (since white in space, and the color covariance is applied after).
# Then after color mixing by C, the covariance per channel becomes C * (var_spatial_signal * I) * C^T? Actually, the signal before C is g*h*x_p, which has covariance var_spatial_signal * Sigma_x_orig? Wait, the color covariance of x_p is Sigma_x_orig. So (g*h*x_p) has covariance var_spatial_signal * Sigma_x_orig (since spatial and color are separable). Then after multiplying by C, the covariance is C * (var_spatial_signal * Sigma_x_orig) * C^T.
# Then after M, the signal part covariance is M * C * (var_spatial_signal * Sigma_x_orig) * C^T * M^T.
# The noise part: n is white with covariance Sigma_n. After filter g, covariance = var_noise_spatial * Sigma_n, where var_noise_spatial = (sum(g**2)**2). Then after M: M * (var_noise_spatial * Sigma_n) * M^T.
L2_g = np.sum(g**2)
var_spatial_noise = L2_g**2
Sigma_hat = M_opt @ C_mat @ (var_spatial_signal * Sigma_x_orig) @ C_mat.T @ M_opt.T + M_opt @ (var_spatial_noise * Sigma_n) @ M_opt.T
print("Sigma_hat:\n", Sigma_hat)

# 11. Compute expected ReLU output mean at conv1 for D_orig and D_cam
# For D_orig: input to conv1 is x_orig. conv1 pre-activation: z1 = conv1_w * x_orig + conv1_b.
# Since conv1_w is a set of filters, the per-channel pre-activation mean is: E[z1_j] = sum_c K1[j,c] * E[x_orig_c] + conv1_b[j] = conv1_b[j] because E[x_orig]=0.
# Variance of z1_j: Var(z1_j) = sum_c ||conv1_w[j,c]||_F^2 * var_x_target? Actually, need to account for color correlation. If input color covariance is Sigma_x_orig, then Var(z1_j) = sum_{c1,c2} (conv1_w[j,c1] flattened) * (Sigma_x_orig)_{c1,c2} * (conv1_w[j,c2] flattened). For white spatial, the spatial part just multiplies the variance. So Var(z1_j) = var_x_target * (w_j^T (Sigma_x_orig / var_x_target? Wait, we need to separate color and spatial. Let's define the spatial variance is var_x_target, and the color covariance matrix is Sigma_c_norm = Sigma_x_orig / var_x_target? Actually, Sigma_x_orig = var_x_target * Sigma_c_unit, where Sigma_c_unit has trace 3? No, we defined Sigma_x_orig = 1.333 * Sigma_p, and Sigma_p has trace 3. So Sigma_c_unit = Sigma_p / (trace/3)? This is messy. Let's just assume color and spatial are independent: the covariance of the input pixel vector is Sigma_x_orig. When we apply a convolution, the output variance for a specific output channel j is: Var(z1_j) = sum_{c1,c2} (sum_{u,v} conv1_w[j,c1,u,v] * conv1_w[j,c2,u,v]) * (Sigma_x_orig)_{c1,c2} * (spatial correlation factor). For white spatial input, the spatial correlation factor is 1 (since pixels are independent, the variance of the weighted sum is the sum of squared weights). So Var(z1_j) = sum_{c1,c2} (inner product of conv1_w[j,c1] and conv1_w[j,c2]) * (Sigma_x_orig)_{c1,c2}. Let's compute that.

# For each filter j, the variance is: w_flat = conv1_w[j].reshape(-1) (length 45). The covariance matrix of the input patch (flattened) is Sigma_x_orig ⊗ I_spatial? Since spatial white, the 45x45 covariance is block diagonal with blocks equal to Sigma_x_orig repeated for each spatial position? Actually, the input patch is 3 channels x 3x5 spatial. The covariance between two pixels at different spatial positions is zero (white). So the full covariance of the flattened input patch is: for each spatial position (u,v), the 3x3 color covariance is Sigma_x_orig. And different spatial positions are independent. So the total covariance is a block diagonal matrix with 15 blocks of Sigma_x_orig. Then the variance of z1_j = w_flat^T * diag(Sigma_x_orig, ..., Sigma_x_orig) * w_flat = sum_{u,v} (w_j[:, u, v]^T * Sigma_x_orig * w_j[:, u, v]). So we can compute it by summing over spatial positions.

def compute_conv_output_variance(conv_w, Sigma_in):
    # conv_w shape (out_ch, in_ch, kh, kw)
    out_ch = conv_w.shape[0]
    in_ch = conv_w.shape[1]
    kh, kw = conv_w.shape[2], conv_w.shape[3]
    var_out = np.zeros(out_ch)
    for j in range(out_ch):
        total = 0.0
        for u in range(kh):
            for v in range(kw):
                w_vec = conv_w[j, :, u, v]  # (in_ch,)
                total += w_vec @ Sigma_in @ w_vec
        var_out[j] = total
    return var_out

# Also need the mean of pre-activation: for original, mean_z1 = conv1_b.
# For D_cam, the input is x_hat with covariance Sigma_hat. We'll use the new conv1 weights.
# Compute Var(z1_orig) and Var(z1_cam) using the respective input covariances and conv1 weights.

# Original:
var_z1_orig = compute_conv_output_variance(conv1_w, Sigma_x_orig)
mean_z1_orig = conv1_b.copy()

# Camera (with new conv1):
var_z1_cam = compute_conv_output_variance(new_conv1_w, Sigma_hat)
mean_z1_cam = new_conv1_b.copy()

# Now, the ReLU output mean:
def relu_mean(mu, var):
    # for Gaussian z ~ N(mu, var), E[ReLU(z)] = mu * Phi(mu/sigma) + sigma * phi(mu/sigma)
    sigma = np.sqrt(var)
    # handle zero variance
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = mu / sigma
    phi_ratio = np.exp(-0.5 * ratio**2) / np.sqrt(2*np.pi)
    Phi_ratio = 0.5 * (1.0 + np.erf(ratio / np.sqrt(2)))
    mean_relu = mu * Phi_ratio + sigma * phi_ratio
    # where mu=0, ratio=0, Phi=0.5, phi=1/sqrt(2pi) => mean_relu = sigma * 0.3989
    return mean_relu

mean_a1_orig = relu_mean(mean_z1_orig, var_z1_orig)
mean_a1_cam = relu_mean(mean_z1_cam, var_z1_cam)

print("mean_a1_orig first 8:", mean_a1_orig[:8])
print("mean_a1_cam first 8:", mean_a1_cam[:8])

# 12. Adjust conv2_b to align the mean pre-activation
# conv2: z2 = conv2_w * a1 + conv2_b
# The mean of z2 is: mean_z2 = K2 @ mean_a1 + conv2_b, where K2[j,c] = sum_{u,v} conv2_w[j,c,u,v]
K2 = np.sum(conv2_w, axis=(2,3))  # (64, 32)
# Original mean_z2_orig = K2 @ mean_a1_orig + conv2_b
# We want new conv2_b such that mean_z2_cam = mean_z2_orig
# new conv2_b = conv2_b + K2 @ (mean_a1_orig - mean_a1_cam)
delta_a1 = mean_a1_orig - mean_a1_cam
new_conv2_b = conv2_b + K2 @ delta_a1

print("Adjusted conv2_b (first 8):", new_conv2_b[:8] - conv2_b[:8])

# Save candidate_final2 with adjusted conv1 and conv2
answer = {}
for name in ['conv1_w','conv1_b','conv2_w','conv2_b','conv3_w','conv3_b',
             'conv4_w','conv4_b','conv5_w','conv5_b','conv6_w','conv6_b',
             'attn_q','fc1_w','fc1_b','fc2_w','fc2_b']:
    if name == 'conv1_w':
        answer[name] = new_conv1_w
    elif name == 'conv1_b':
        answer[name] = new_conv1_b
    elif name == 'conv2_b':
        answer[name] = new_conv2_b
    else:
        answer[name] = W[name].copy()

np.savez('/work/answer.npz', **answer)
print("Saved answer.npz with adjusted conv1 and conv2_b")
