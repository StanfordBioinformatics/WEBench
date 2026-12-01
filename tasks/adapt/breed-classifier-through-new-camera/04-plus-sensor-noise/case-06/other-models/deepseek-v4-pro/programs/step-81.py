# WHY: Derive optimal Wiener filter g (11 taps) and color matrix M analytically, using conv1 statistics and linear camera model.
# Then absorb into conv1. No EXECUTE used.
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

# 1D marginal power spectrum
S_p_1d = (np.mean(P_filt, axis=0) + np.mean(P_filt, axis=1)) / 2.0
eps_s = 1e-3
S_x_1d = 1.0 / (S_p_1d + eps_s)
df = 1.0 / N_fft
total_power = np.sum(S_x_1d) * df
S_x_1d = S_x_1d / total_power  # integral = 1
var_x = 1.333  # typical variance of standardized uniform images
S_x_1d = S_x_1d * var_x

# 2. Estimate color covariance Sigma_p from conv1 filters
Sigma_p = np.zeros((3,3), dtype=np.float64)
for j in range(32):
    W_j = conv1_w[j].reshape(3, -1)
    Sigma_p += W_j @ W_j.T
Sigma_p /= 32
trace_Sigma = np.trace(Sigma_p)
Sigma_p = Sigma_p * (3.0 / trace_Sigma)  # normalize trace to 3

# 3. Linearized camera model matrices
C_mat = np.diag(cam_gamma) @ (cam_gain * cam_mix)  # 3x3
noise_var_u = noise0**2 + noise1**2 * 0.5
noise_std_x_y = 4.0 * cam_gamma * np.sqrt(noise_var_u)
Sigma_n = np.diag(noise_std_x_y**2)
noise_var_avg = np.mean(noise_std_x_y**2)

# 4. Frequency response of blur
h_pad = np.zeros(N_fft)
h_pad[:len(h)] = h
H_1d = np.fft.fft(h_pad).real  # real because symmetric

# 5. Search for optimal lambda (Wiener regularization)
lambdas = np.logspace(-4, 2, 50)
best_mse = np.inf
best_g = None
best_M = None
best_c = None

for lam in lambdas:
    # Wiener filter
    G_1d = H_1d * S_x_1d / (H_1d**2 * S_x_1d + lam * noise_var_avg)
    # Inverse FFT to get filter
    g_full = np.fft.ifft(G_1d).real
    # Extract 11 central taps
    peak_idx = np.argmax(np.abs(g_full))
    if peak_idx < 5: peak_idx = 5
    if peak_idx > N_fft - 6: peak_idx = N_fft - 6
    g = g_full[peak_idx-5:peak_idx+6]
    g = (g + g[::-1]) / 2
    g = g / g.sum()
    
    # Frequency response of g (centered at 0)
    g_centered = np.zeros(N_fft)
    g_centered[:len(g)] = g
    g_centered = np.roll(g_centered, - (len(g)//2))
    G_1d_full = np.fft.fft(g_centered).real
    
    # Compute integrals
    I_S_1d = np.sum(S_x_1d) * df  # = var_x
    I_SGH_1d = np.sum(S_x_1d * G_1d_full * H_1d) * df
    I_SG2H2_1d = np.sum(S_x_1d * (G_1d_full * H_1d)**2) * df
    I_G2_1d = np.sum(G_1d_full**2) * df
    
    I_S = I_S_1d**2
    I_SGH = I_SGH_1d**2
    I_SG2H2 = I_SG2H2_1d**2
    I_G2 = I_G2_1d**2
    
    # Optimal color matrix M
    Sigma_xp_yg = I_SGH * Sigma_p @ C_mat.T
    Sigma_yg = I_SG2H2 * C_mat @ Sigma_p @ C_mat.T + I_G2 * Sigma_n
    try:
        M_opt = Sigma_xp_yg @ np.linalg.inv(Sigma_yg)
    except np.linalg.LinAlgError:
        continue
    
    # Bias c to ensure zero mean
    Cov_b = np.eye(3) / 12.0
    A_mat = cam_gain * cam_mix
    Cov_u = A_mat @ Cov_b @ A_mat.T
    Var_u = np.diag(Cov_u)
    Var_v = Var_u + noise_var_u
    E_y = 0.5 + cam_gamma * (cam_gamma - 1.0) * Var_v
    mean_x_y = 4.0 * E_y - 2.0
    c = - M_opt @ mean_x_y
    
    # Compute theoretical MSE
    # ErrCov = Sigma_x_total - 2*I_SGH*Sym(Sigma_p @ C.T @ M.T) + M @ (I_SG2H2*C @ Sigma_p @ C.T + I_G2*Sigma_n) @ M.T
    Sigma_x_total = I_S * Sigma_p
    ErrCov = Sigma_x_total - 2 * I_SGH * (Sigma_p @ C_mat.T @ M_opt.T)  # actually symmetric, but we'll compute trace
    # The cross term: E[x_p x_hat^T] = I_SGH * Sigma_p @ C.T @ M.T
    # So ErrCov = Sigma_x_total - I_SGH*(Sigma_p @ C.T @ M.T + M @ C @ Sigma_p) + M @ Sigma_yg @ M.T
    cross = I_SGH * (Sigma_p @ C_mat.T @ M_opt.T + M_opt @ C_mat @ Sigma_p)
    ErrCov = Sigma_x_total - cross + M_opt @ Sigma_yg @ M_opt.T
    mse = np.trace(ErrCov)
    
    if mse < best_mse:
        best_mse = mse
        best_g = g.copy()
        best_M = M_opt.copy()
        best_c = c.copy()

print(f"Best lambda found: mse={best_mse:.4f}")
print("Best g:", best_g)
print("Best M:\n", best_M)
print("Best c:", best_c)

# Absorb into conv1
G2 = np.outer(best_g, best_g)
new_conv1_w = np.zeros_like(conv1_w)
for j in range(32):
    for d in range(3):
        temp = np.zeros((3,5), dtype=np.float64)
        for ch in range(3):
            temp += best_M[ch, d] * conv1_w[j, ch]
        full_conv = convolve2d(temp, G2, mode='full')
        new_conv1_w[j, d] = full_conv[5:8, 5:10]

new_conv1_b = conv1_b.copy()
for j in range(32):
    extra = 0.0
    for ch in range(3):
        extra += best_c[ch] * np.sum(conv1_w[j, ch])
    new_conv1_b[j] += extra

print("new_conv1_w min max:", new_conv1_w.min(), new_conv1_w.max())
print("new_conv1_b min max:", new_conv1_b.min(), new_conv1_b.max())

# Save candidate_opt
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
np.savez('/work/candidate_opt.npz', **answer)
print("Saved candidate_opt.npz")
