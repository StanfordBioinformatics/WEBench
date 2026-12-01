# WHY: Design optimal linear inverse camera (M, g, b) by minimizing MSE on synthetic natural images.
import numpy as np
from scipy.ndimage import convolve1d, gaussian_filter
from scipy.optimize import minimize

# Generate 800 synthetic natural images (3,64,64) with 1/f^2 power spectrum
np.random.seed(42)
n_images = 800
size = 64
channels = 3
p_imgs = np.empty((n_images, channels, size, size), dtype=np.float64)
for i in range(n_images):
    for c in range(channels):
        # Random phase
        phase = np.random.rand(size, size) * 2 * np.pi
        fy = np.fft.fftfreq(size).reshape(-1, 1)
        fx = np.fft.fftfreq(size).reshape(1, -1)
        freq = np.sqrt(fx**2 + fy**2)
        freq[0,0] = 1.0
        mag = 1.0 / (freq**2 + 1e-2)  # 1/f^2 with low-freq cutoff
        F = mag * np.exp(1j * phase)
        img = np.fft.ifft2(F).real
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        p_imgs[i, c] = img
print("Generated p_imgs")

# Camera parameters
cam_blur = W['cam_blur'].astype(np.float64)
cam_blur = cam_blur / cam_blur.sum()
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']
A = cam_gain * cam_mix

# Apply camera (deterministic) to get y
y_imgs = np.empty_like(p_imgs)
for i in range(n_images):
    # Blur
    b = np.empty_like(p_imgs[i])
    for c in range(channels):
        pad = 5
        p_pad = np.pad(p_imgs[i,c], pad, mode='reflect')
        temp = convolve1d(p_pad, cam_blur, axis=0, mode='constant')
        temp = convolve1d(temp, cam_blur, axis=1, mode='constant')
        b[c] = temp[pad:-pad, pad:-pad]
    # Color + gain
    b_centered = b - 0.5
    b_flat = b_centered.transpose(1,2,0).reshape(-1,3)
    u_flat = b_flat @ A.T + 0.5
    u = u_flat.reshape(size, size, 3).transpose(2,0,1)
    # Gamma
    y = np.empty_like(u)
    for c in range(channels):
        y[c] = 0.5 * (2.0 * u[c]) ** cam_gamma[c]
    y_imgs[i] = y
print("Applied camera")

# Flatten images for regression: we'll use a subset of pixels to speed up
# Take every 4th pixel in each spatial dim -> 16x16 per image
sub = 4
h_sub, w_sub = size//sub, size//sub
n_pixels = n_images * h_sub * w_sub
P = np.empty((n_pixels, 3), dtype=np.float64)
Y = np.empty((n_pixels, 3), dtype=np.float64)
idx = 0
for i in range(n_images):
    for h in range(0, size, sub):
        for w in range(0, size, sub):
            P[idx] = p_imgs[i, :, h, w]
            Y[idx] = y_imgs[i, :, h, w]
            idx += 1
print(f"Subsampled pixels: {n_pixels}")

# We want to find M (3x3) and b (3,) and a 1D filter g (11 taps) that minimize MSE
# p_pred = M @ (g * y) + b, with g applied separably per channel.
# We'll optimize g as symmetric 11-tap filter (6 variables: center and 5 pairs).
# To apply g efficiently to all pixels, we can pre-convolve y images with candidate g.
# But g changes during optimization, so we need to re-convolve. That's slow for 800 images.
# Instead, we can do optimization on a per-pixel basis assuming the convolution is local? Not exactly.
# Let's do a simpler approach: first find optimal M and b without deblur, then find deblur filter g given M,b.
# Actually, we can do alternating least squares: given g, M and b are linear; given M,b, g is linear.
# We'll use a few iterations.

# Initial g: from Wiener filter with eps=0.05? Let's use a Gaussian with sigma = sqrt(sigma_h^2)? Actually, start with delta (no deblur)
g_init = np.zeros(11)
g_init[5] = 1.0  # delta

# Precompute convolved y for a given g
def apply_g_to_images(y_imgs, g):
    yg = np.empty_like(y_imgs)
    for i in range(n_images):
        for c in range(3):
            pad = 5
            y_pad = np.pad(y_imgs[i,c], pad, mode='reflect')
            temp = convolve1d(y_pad, g, axis=0, mode='constant')
            temp = convolve1d(temp, g, axis=1, mode='constant')
            yg[i,c] = temp[pad:-pad, pad:-pad]
    return yg

# For speed, we can do optimization using only a small subset of images (e.g., 100) at full resolution.
# Let's select first 100 images.
n_opt = 100
p_opt = p_imgs[:n_opt]
y_opt = y_imgs[:n_opt]

# Objective function for g: we'll solve M and b in closed form given g, then return MSE.
def solve_Mb(y_conv, P_flat):
    # y_conv: (N,3,H,W), P_flat: (N*H*W, 3)
    # flatten y_conv
    Y_flat = y_conv.transpose(0,2,3,1).reshape(-1, 3)
    # Add bias term
    A_mat = np.hstack([Y_flat, np.ones((Y_flat.shape[0], 1))])
    # Solve for each output channel
    M = np.zeros((3,3))
    b = np.zeros(3)
    for c in range(3):
        coeff, _, _, _ = np.linalg.lstsq(A_mat, P_flat[:, c], rcond=None)
        M[c] = coeff[:3]
        b[c] = coeff[3]
    pred = Y_flat @ M.T + b
    mse = np.mean((pred - P_flat)**2)
    return M, b, mse

def objective(params):
    g = np.zeros(11)
    g[5] = params[0]
    g[4] = g[6] = params[1]
    g[3] = g[7] = params[2]
    g[2] = g[8] = params[3]
    g[1] = g[9] = params[4]
    g[0] = g[10] = params[5]
    # Normalize g to sum 1?
    # We'll not force sum=1, but we can penalize deviation if needed.
    # Apply g to y_opt
    yg = apply_g_to_images(y_opt, g)
    # Flatten and solve M,b
    M, b, mse = solve_Mb(yg, p_opt.reshape(n_opt*size*size, 3))
    return mse

# Initial parameters: delta
init_params = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
res = minimize(objective, init_params, method='Nelder-Mead', options={'maxiter': 500, 'xatol': 1e-6, 'fatol': 1e-6})
print("Optimization result:", res.message)
print("Final MSE:", res.fun)
opt_params = res.x
g_opt = np.zeros(11)
g_opt[5] = opt_params[0]
g_opt[4] = g_opt[6] = opt_params[1]
g_opt[3] = g_opt[7] = opt_params[2]
g_opt[2] = g_opt[8] = opt_params[3]
g_opt[1] = g_opt[9] = opt_params[4]
g_opt[0] = g_opt[10] = opt_params[5]
print("Optimized g:", g_opt)

# Compute final M and b
yg = apply_g_to_images(y_opt, g_opt)
M_opt, b_opt, _ = solve_Mb(yg, p_opt.reshape(n_opt*size*size, 3))
print("M_opt:\n", M_opt)
print("b_opt:", b_opt)

# Check convolution of g_opt with h
h = cam_blur
conv_gh = np.convolve(g_opt, h, mode='full')
center = len(conv_gh)//2
print("(g_opt*h) center:", conv_gh[center])
print("g_opt sum:", g_opt.sum())
