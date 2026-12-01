# WHY: Compute optimal M and g using source conv1 statistics, with proper integrals and bias, then absorb into conv1.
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
h = cam_blur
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
        padded = np.zeros((N_fft, N_fft))
        h_start = (N_fft - 3) // 2
        w_start = (N_fft - 5) // 2
        padded[h_start:h_start+3, w_start:w_start+5] = kernel
        F = np.fft.fft2(padded)
        P_filt += np.abs(F)**2
        count += 1
P_filt /= count

# Convert to 1D marginal power spectrum (average over angles)
S_p_1d = (np.mean(P_filt, axis=0) + np.mean(P_filt, axis=1)) / 2.0
eps = 1e-3
S_x_1d = 1.0 / (S_p_1d + eps)
# Normalize to unit integral over full frequency range
df = 1.0 / N_fft
total_power = np.sum(S_x_1d) * df
S_x_1d = S_x_1d / total_power  # integral = 1

# Scale to have total variance = 1.333 (typical for uniform distribution standardized to [-2,2])
var_x = 1.333
S_x_1d = S_x_1d * var_x

# 2. Estimate color covariance Sigma_p from conv1 filters
Sigma_p = np.zeros((3,3), dtype=np.float64)
for j in range(32):
    W_j = conv1_w[j].reshape(3, -1)  # (3, 15)
    Sigma_p += W_j @ W_j.T
Sigma_p /= 32
trace_Sigma = np.trace(Sigma_p)
Sigma_p = Sigma_p * (3.0 / trace_Sigma)  # normalize trace to 3

# 3. Linearized camera model
C_mat = np.diag(cam_gamma) @ (cam_gain * cam_mix)  # 3x3
noise_var_u = noise0**2 + noise1**2 * 0.5  # at u=0.5
noise_std_x_y = 4.0 * cam_gamma * np.sqrt(noise_var_u)
Sigma_n = np.diag(noise_std_x_y**2)
noise_var_avg = np.mean(noise_std_x_y**2)

# 4. Frequency responses
h_pad = np.zeros(N_fft)
h_pad[:len(h)] = h
H_1d = np.fft.fft(h_pad)  # length N_fft

# 5. Design Wiener deblur filter g (11 taps)
G_1d = np.conj(H_1d) * S_x_1d / (np.abs(H_1d)**2 * S_x_1d + noise_var_avg)
g_full = np.fft.ifft(G_1d).real
peak_idx = np.argmax(np.abs(g_full))
if peak_idx < 5: peak_idx = 5
if peak_idx > N_fft - 6: peak_idx = N_fft - 6
g = g_full[peak_idx-5:peak_idx+6]
g = (g + g[::-1]) / 2
g = g / g.sum()

# Compute frequency response of g (centered at index 0)
g_centered = np.zeros(N_fft)
g_centered[:len(g)] = g
g_centered = np.roll(g_centered, - (len(g)//2))
G_1d_full = np.fft.fft(g_centered)

# 6. Compute integrals
I_S_1d = np.sum(S_x_1d) * df  # = var_x
I_SGH_1d = np.sum(S_x_1d * G_1d_full * H_1d) * df  # cross
I_SG2H2_1d = np.sum(S_x_1d * np.abs(G_1d_full * H_1d)**2) * df
I_G2_1d = np.sum(np.abs(G_1d_full)**2) * df

# 2D integrals are squares due to separability
I_S = I_S_1d**2
I_SGH = I_SGH_1d**2
I_SG2H2 = I_SG2H2_1d**2
I_G2 = I_G2_1d**2

print("I_S:", I_S, "I_SGH:", I_SGH, "I_SG2H2:", I_SG2H2, "I_G2:", I_G2)

# 7. Optimal color matrix M
Sigma_xp_yg = I_SGH * Sigma_p @ C_mat.T
Sigma_yg = I_SG2H2 * C_mat @ Sigma_p @ C_mat.T + I_G2 * Sigma_n
M_opt = Sigma_xp_yg @ np.linalg.inv(Sigma_yg)
print("M_opt:\n", M_opt)

# 8. Compute bias c
# Mean of x_y under uniform p assumption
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

# Check magnitude
if np.any(np.abs(new_conv1_w) > 1e6) or np.any(np.abs(new_conv1_b) > 1e6):
    print("ERROR: weights exceed 1e6")
else:
    print("Weights within limits")

# Save candidate_analytic2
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
np.savez('/work/candidate_analytic2.npz', **answer)
print("Saved candidate_analytic2.npz")
