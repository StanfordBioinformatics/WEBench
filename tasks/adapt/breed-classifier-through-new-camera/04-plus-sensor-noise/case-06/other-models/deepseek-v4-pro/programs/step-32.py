# WHY: Jointly optimize deblur filter g (symmetric 11-tap) and color matrix M (3x3) and bias b (3) 
# to minimize MSE between p and p_est = M(g*y) + b on synthetic natural images.
# Then absorb into conv1.
import numpy as np
from scipy.ndimage import convolve1d, gaussian_filter
from scipy.signal import convolve2d
from scipy.optimize import minimize

# Camera parameters
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']
cam_blur = W['cam_blur'] / W['cam_blur'].sum()
h = cam_blur.astype(np.float64)
A_mat = cam_gain * cam_mix

# Generate 50 synthetic natural images (3,64,64)
np.random.seed(42)
n_opt = 50
size = 64
channels = 3
p_imgs = np.empty((n_opt, channels, size, size), dtype=np.float64)
for i in range(n_opt):
    for c in range(channels):
        phase = np.random.rand(size, size) * 2 * np.pi
        fy = np.fft.fftfreq(size).reshape(-1, 1)
        fx = np.fft.fftfreq(size).reshape(1, -1)
        freq = np.sqrt(fx**2 + fy**2)
        freq[0,0] = 1.0
        mag = 1.0 / (freq**2 + 1e-2)  # 1/f^2
        F = mag * np.exp(1j * phase)
        img = np.fft.ifft2(F).real
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        p_imgs[i, c] = img

# Apply camera (deterministic, no noise for simplicity)
def apply_camera(p_imgs):
    N, C, H, W = p_imgs.shape
    # blur
    b = np.empty_like(p_imgs)
    for i in range(N):
        for c in range(C):
            pad = 5
            p_pad = np.pad(p_imgs[i,c], pad, mode='reflect')
            temp = convolve1d(p_pad, h, axis=0, mode='constant')
            temp = convolve1d(temp, h, axis=1, mode='constant')
            b[i,c] = temp[pad:-pad, pad:-pad]
    # color + gain
    b_centered = b - 0.5
    b_flat = b_centered.transpose(0,2,3,1).reshape(-1,3)
    u_flat = b_flat @ A_mat.T + 0.5
    u = u_flat.reshape(N, H, W, 3).transpose(0,3,1,2)
    # gamma
    y = np.empty_like(u)
    for c in range(C):
        y[:,c] = 0.5 * (2.0 * u[:,c]) ** cam_gamma[c]
    return y

y_imgs = apply_camera(p_imgs)
print("Generated y_imgs")

# Flatten to pixel arrays for regression (subsample every 2nd pixel to speed up)
sub = 2
h_sub, w_sub = size//sub, size//sub
n_pix = n_opt * h_sub * w_sub
P_flat = np.empty((n_pix, 3), dtype=np.float64)
Y_flat = np.empty((n_pix, 3), dtype=np.float64)
idx = 0
for i in range(n_opt):
    for hh in range(0, size, sub):
        for ww in range(0, size, sub):
            P_flat[idx] = p_imgs[i, :, hh, ww]
            Y_flat[idx] = y_imgs[i, :, hh, ww]
            idx += 1
print(f"Pixels: {n_pix}")

# Define function to apply g to y_imgs and return filtered images
def apply_g(y_imgs, g):
    N, C, H, W = y_imgs.shape
    yg = np.empty_like(y_imgs)
    for i in range(N):
        for c in range(C):
            pad = 5
            y_pad = np.pad(y_imgs[i,c], pad, mode='reflect')
            temp = convolve1d(y_pad, g, axis=0, mode='constant')
            temp = convolve1d(temp, g, axis=1, mode='constant')
            yg[i,c] = temp[pad:-pad, pad:-pad]
    return yg

# For a given g (11 symmetric), compute optimal M and b via least squares on subsampled pixels.
def solve_Mb_given_g(g):
    yg = apply_g(y_imgs, g)
    # extract subsampled pixels from yg
    Yg_flat = np.empty_like(P_flat)
    idx = 0
    for i in range(n_opt):
        for hh in range(0, size, sub):
            for ww in range(0, size, sub):
                Yg_flat[idx] = yg[i, :, hh, ww]
                idx += 1
    # Solve P_flat = Yg_flat @ M.T + b (i.e., for each output channel c, P_c = Yg @ M_c + b_c)
    M = np.zeros((3,3))
    b = np.zeros(3)
    for c in range(3):
        A_ls = np.hstack([Yg_flat, np.ones((n_pix, 1))])
        coeff, _, _, _ = np.linalg.lstsq(A_ls, P_flat[:, c], rcond=None)
        M[c] = coeff[:3]
        b[c] = coeff[3]
    pred = Yg_flat @ M.T + b
    mse = np.mean((pred - P_flat)**2)
    return M, b, mse

# Objective function for optimization over g (6 parameters: center and symmetric pairs)
def objective(params):
    g = np.zeros(11)
    g[5] = params[0]
    g[4] = g[6] = params[1]
    g[3] = g[7] = params[2]
    g[2] = g[8] = params[3]
    g[1] = g[9] = params[4]
    g[0] = g[10] = params[5]
    _, _, mse = solve_Mb_given_g(g)
    return mse

# Initial g: identity (delta)
init_params = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
# Use Nelder-Mead with small number of iterations
res = minimize(objective, init_params, method='Nelder-Mead', 
               options={'maxiter': 200, 'xatol': 1e-5, 'fatol': 1e-5})
print("Optimization result:", res.message, "MSE:", res.fun)
opt_params = res.x
g_opt = np.zeros(11)
g_opt[5] = opt_params[0]
g_opt[4] = g_opt[6] = opt_params[1]
g_opt[3] = g_opt[7] = opt_params[2]
g_opt[2] = g_opt[8] = opt_params[3]
g_opt[1] = g_opt[9] = opt_params[4]
g_opt[0] = g_opt[10] = opt_params[5]
print("Optimized g:", g_opt)
print("g sum:", g_opt.sum())

# Get final M and b
M_opt, b_opt, final_mse = solve_Mb_given_g(g_opt)
print("M_opt:\n", M_opt)
print("b_opt:", b_opt)
print("Final MSE:", final_mse)

# Now compute the equivalent transformation for standardized x.
# x_y = 4y - 2, x_p_est = 4p_est - 2 = 4(M(g*y) + b) - 2 = M(g*x_y) + 2M(g*1) + 4b - 2.
# Since g*1 = 1 (if sum(g)=1), but g_opt sum may not be 1. So we need to incorporate that.
g_sum = g_opt.sum()
# x_p_est = M(g*x_y) + (2 * g_sum * M @ 1 + 4b - 2)   # 1 is vector of ones.
# Actually, for a constant image of 1s, g*1 = g_sum * 1.
# So bias per channel: B = 2 * g_sum * (M_opt @ ones(3)) + 4*b_opt - 2
ones = np.ones(3)
B = 2 * g_sum * (M_opt @ ones) + 4 * b_opt - 2
print("B:", B)

# Now absorb into conv1
conv1_w = W['conv1_w'].copy()
conv1_b = W['conv1_b'].copy()

# Build 2D filter G2 = outer(g_opt, g_opt)
G2 = np.outer(g_opt, g_opt)
new_conv1_w = np.zeros_like(conv1_w)
for j in range(32):
    for d in range(3):
        temp = np.zeros((3,5), dtype=np.float64)
        for c in range(3):
            temp += M_opt[c, d] * conv1_w[j, c]
        full_conv = convolve2d(temp, G2, mode='full')  # (13,15)
        new_conv1_w[j, d] = full_conv[5:8, 5:10]

new_conv1_b = conv1_b.copy()
for j in range(32):
    extra = 0.0
    for c in range(3):
        extra += B[c] * np.sum(conv1_w[j, c])
    new_conv1_b[j] += extra

print("new_conv1_w min max:", new_conv1_w.min(), new_conv1_w.max())
print("new_conv1_b min max:", new_conv1_b.min(), new_conv1_b.max())

# Save candidate7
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
np.savez('/work/candidate7.npz', **answer)
print("Saved candidate7.npz")
