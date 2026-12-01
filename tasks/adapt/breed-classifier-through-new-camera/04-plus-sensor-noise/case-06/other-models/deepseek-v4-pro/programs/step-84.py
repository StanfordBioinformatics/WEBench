# WHY: Optimize T, b, g to match the first-layer pre-activation distribution (mean and variance) between original and camera.
import numpy as np
from scipy.signal import convolve2d
from scipy.special import erf
from scipy.optimize import minimize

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

# 1. Original input distribution (x_p)
# Estimate Sigma_x_p from conv1 filters
Sigma_p_est = np.zeros((3,3), dtype=np.float64)
for j in range(32):
    W_j = conv1_w[j].reshape(3, -1)  # (3,15)
    Sigma_p_est += W_j @ W_j.T
Sigma_p_est /= 32
# Normalize to trace=3 (roughly unit variance per channel after scaling)
trace_Sigma = np.trace(Sigma_p_est)
Sigma_p_est = Sigma_p_est * (3.0 / trace_Sigma)
# Scale to actual variance of x_p (uniform in [-2,2] -> variance 1.333 per channel)
var_x = 1.333
Sigma_x_p = var_x * Sigma_p_est  # (3,3)
mean_x_p = np.zeros(3)

# 2. Camera output distribution (x_y)
# Compute Cov(y) using linearized model and uniform p
A_mat = cam_gain * cam_mix
Cov_b = np.eye(3) / 12.0  # uniform in [0,1]
# u = 0.5 + A (b - 0.5) => Cov(u) = A Cov_b A^T
Cov_u = A_mat @ Cov_b @ A_mat.T
# y ≈ 0.5 + gamma * (u - 0.5) => Cov(y) = gamma^2 * Cov_u
Cov_y = np.diag(cam_gamma**2) @ Cov_u
# Add noise: v = u + noise, noise std = sqrt(noise0^2 + noise1^2 * u)
# At u=0.5, noise var = noise0^2 + noise1^2 * 0.5. We approximate noise var as constant.
noise_var_u = noise0**2 + noise1**2 * 0.5
# v = clip(u + noise) => covariance increases by noise_var
Cov_v = Cov_u + noise_var_u * np.eye(3)
# y = 0.5*(2v)^gamma, derivative at v=0.5: dy/dv = gamma
# So Cov(y) = gamma^2 * Cov_v
Cov_y = np.diag(cam_gamma**2) @ Cov_v
# Standardized x_y = 4y - 2 => Cov(x_y) = 16 * Cov(y)
Cov_x_y = 16.0 * Cov_y
mean_x_y = np.zeros(3)  # approximate; we'll compute exact mean later

# 3. Pre-activation statistics for original
# For each output channel j, the variance of z1_j = sum_{c1,c2,u,v} conv1_w[j,c1,u,v] * conv1_w[j,c2,u,v] * (Sigma_x_p)_{c1,c2}
# Since spatial white, variance sums over spatial positions.
var_z1_orig = np.zeros(32)
for j in range(32):
    total = 0.0
    for u in range(3):
        for v in range(5):
            w_vec = conv1_w[j, :, u, v]  # (3,)
            total += w_vec @ Sigma_x_p @ w_vec
    var_z1_orig[j] = total
mean_z1_orig = conv1_b.copy()  # since mean_x_p=0

# Function to compute mean and var of z1 given T, b, g
def compute_z1_stats(g, T, b):
    # g: length 11, T: (3,3), b: (3,)
    # Build new conv1_w and conv1_b
    G2 = np.outer(g, g)
    new_conv1_w = np.zeros_like(conv1_w)
    for j in range(32):
        for d in range(3):
            temp = np.zeros((3,5), dtype=np.float64)
            for c in range(3):
                temp += T[c, d] * conv1_w[j, c]
            full_conv = convolve2d(temp, G2, mode='full')
            new_conv1_w[j, d] = full_conv[5:8, 5:10]
    new_conv1_b = conv1_b.copy()
    for j in range(32):
        extra = 0.0
        for c in range(3):
            extra += b[c] * np.sum(conv1_w[j, c])
        new_conv1_b[j] += extra
    
    # Covariance of g*x_y: spatial factor = (sum g^2)^2
    L2_g = np.sum(g**2)
    spatial_factor = L2_g**2
    Cov_x_yg = spatial_factor * Cov_x_y  # approximate white after deblur? Actually, this assumes g*x_y is white with this covariance. Better: we could use the actual spectrum. But for now.
    
    # Covariance of x_hat = T * Cov_x_yg * T^T
    Cov_x_hat = T @ Cov_x_yg @ T.T
    
    # Mean of x_hat: mean_x_hat = T * (spatial_factor? Actually, mean of g*x_y: since x_y has zero mean, mean is zero) + b = b
    mean_x_hat = b.copy()  # since mean_x_y=0 (approx)
    
    # Now compute Var(z1_cam) using new_conv1_w and Cov_x_hat
    var_z1_cam = np.zeros(32)
    for j in range(32):
        total = 0.0
        for u in range(3):
            for v in range(5):
                w_vec = new_conv1_w[j, :, u, v]  # (3,)
                total += w_vec @ Cov_x_hat @ w_vec
        var_z1_cam[j] = total
    
    # Mean of z1_cam: new_conv1_b + convolution with mean_x_hat
    mean_z1_cam = new_conv1_b.copy()
    for j in range(32):
        # The term from mean_x_hat: sum_c mean_x_hat[c] * sum_{u,v} new_conv1_w[j,c,u,v]
        extra = 0.0
        for c in range(3):
            extra += mean_x_hat[c] * np.sum(new_conv1_w[j, c])
        mean_z1_cam[j] += extra
    
    return mean_z1_cam, var_z1_cam, new_conv1_w, new_conv1_b

# 4. Objective function: squared error between z1 statistics
def objective(params):
    g = np.zeros(11)
    g[5] = params[0]
    g[4] = g[6] = params[1]
    g[3] = g[7] = params[2]
    g[2] = g[8] = params[3]
    g[1] = g[9] = params[4]
    g[0] = g[10] = params[5]
    T = params[6:15].reshape(3,3)
    b = params[15:18]
    
    mean_cam, var_cam, _, _ = compute_z1_stats(g, T, b)
    # Normalize error by typical scales
    mean_err = np.sum((mean_cam - mean_z1_orig)**2) / 32
    var_err = np.sum((var_cam - var_z1_orig)**2) / 32
    # Penalize large weights
    reg = 1e-6 * (np.sum(g**2) + np.sum(T**2) + np.sum(b**2))
    return mean_err + var_err + reg

# Initial parameters: from candidate3 or answer
# Let's start with g from earlier Wiener (lambda=0.05), T from M_reg, b from c.
# We'll use the values from candidate10 (which had reasonable weights)
init_g = np.array([0.61079514, 0.35032031, -0.03247083, -0.12537838, -0.03206266, 0.03418802])  # from candidate10? Actually that g had center 0.61. Let's just use delta.
init_T = np.eye(3) * 8.0  # rough scaling
init_b = np.zeros(3)
init_params = np.concatenate([init_g, init_T.flatten(), init_b])

# Run optimization (Nelder-Mead, few iterations)
res = minimize(objective, init_params, method='Nelder-Mead', 
               options={'maxiter': 300, 'xatol': 1e-6, 'fatol': 1e-6})
print("Optimization result:", res.message)
opt_params = res.x
g_opt = np.zeros(11)
g_opt[5] = opt_params[0]
g_opt[4] = g_opt[6] = opt_params[1]
g_opt[3] = g_opt[7] = opt_params[2]
g_opt[2] = g_opt[8] = opt_params[3]
g_opt[1] = g_opt[9] = opt_params[4]
g_opt[0] = g_opt[10] = opt_params[5]
T_opt = opt_params[6:15].reshape(3,3)
b_opt = opt_params[15:18]

print("Optimal g:", g_opt)
print("Optimal T:\n", T_opt)
print("Optimal b:", b_opt)

# Compute final stats
mean_cam, var_cam, new_conv1_w, new_conv1_b = compute_z1_stats(g_opt, T_opt, b_opt)
print("Mean z1 orig first 8:", mean_z1_orig[:8])
print("Mean z1 cam  first 8:", mean_cam[:8])
print("Var z1 orig first 8:", var_z1_orig[:8])
print("Var z1 cam  first 8:", var_cam[:8])

# Check magnitude
if np.any(np.abs(new_conv1_w) > 1e6) or np.any(np.abs(new_conv1_b) > 1e6):
    print("Weights too large, abort.")
else:
    print("Weights within limits.")

# Save answer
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
np.savez('/work/answer.npz', **answer)
print("Saved answer.npz")
