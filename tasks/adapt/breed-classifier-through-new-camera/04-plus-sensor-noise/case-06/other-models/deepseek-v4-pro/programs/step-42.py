# WHY: Jointly optimize deblur filter g (symmetric 11-tap) and color matrix M, bias c via least squares on 1D slices from synthetic images.
import numpy as np
from scipy.ndimage import convolve1d
from scipy.signal import convolve
from scipy.linalg import lstsq

# Camera parameters
cam_blur = W['cam_blur'].astype(np.float64)
cam_blur = cam_blur / cam_blur.sum()
h = cam_blur  # length 11
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']
A_mat = cam_gain * cam_mix
noise0 = W['cam_noise'][0]
noise1 = W['cam_noise'][1]

# 1. Generate synthetic natural images (20 images, 64x64)
np.random.seed(1234)
n_img = 20
size = 64
channels = 3
p_imgs = np.empty((n_img, channels, size, size), dtype=np.float64)
for i in range(n_img):
    for c in range(channels):
        phase = np.random.rand(size, size) * 2 * np.pi
        fy = np.fft.fftfreq(size).reshape(-1, 1)
        fx = np.fft.fftfreq(size).reshape(1, -1)
        freq = np.sqrt(fx**2 + fy**2)
        freq[0,0] = 1.0
        mag = 1.0 / (freq**2 + 0.02)  # 1/f^2
        F = mag * np.exp(1j * phase)
        img = np.fft.ifft2(F).real
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        p_imgs[i, c] = img

# Apply camera (with noise, but fixed noise draw? We'll use random noise for each pixel)
def apply_camera_full(p_imgs, noise_draw=None):
    N, C, H, W = p_imgs.shape
    if noise_draw is None:
        noise_draw = np.random.randn(N, C, H, W)
    # Blur
    b = np.empty_like(p_imgs)
    for i in range(N):
        for c in range(C):
            pad = 5
            p_pad = np.pad(p_imgs[i,c], pad, mode='reflect')
            temp = convolve1d(p_pad, h, axis=0, mode='constant')
            temp = convolve1d(temp, h, axis=1, mode='constant')
            b[i,c] = temp[pad:-pad, pad:-pad]
    # Color + gain
    b_centered = b - 0.5
    b_flat = b_centered.transpose(0,2,3,1).reshape(-1,3)
    u_flat = b_flat @ A_mat.T + 0.5
    u = u_flat.reshape(N, H, W, 3).transpose(0,3,1,2)
    # Noise
    noise_std = np.sqrt(noise0**2 + noise1**2 * u)
    v = np.clip(u + noise_draw * noise_std, 0.0, 1.0)
    # Gamma
    y = np.empty_like(v)
    for c in range(C):
        y[:,c] = 0.5 * (2.0 * v[:,c]) ** cam_gamma[c]
    return y, b

np.random.seed(5678)
noise_draw = np.random.randn(n_img, channels, size, size)
y_imgs, b_imgs = apply_camera_full(p_imgs, noise_draw)
print("Generated images with noise.")

# 2. Pointwise linear regression: b ≈ M_point @ y + c_point
# Flatten all pixels
P_pix = p_imgs.transpose(0,2,3,1).reshape(-1, 3)
Y_pix = y_imgs.transpose(0,2,3,1).reshape(-1, 3)
# Solve per output channel
M_point = np.zeros((3,3))
c_point = np.zeros(3)
for ch in range(3):
    A_reg = np.hstack([Y_pix, np.ones((Y_pix.shape[0], 1))])
    coeff, _, _, _ = np.linalg.lstsq(A_reg, P_pix[:, ch], rcond=None)
    M_point[ch] = coeff[:3]
    c_point[ch] = coeff[3]
print("M_point:\n", M_point)
print("c_point:", c_point)

# 3. Target z for deblur: we want g * y ≈ z, where z = M_point^{-1} (p - c_point)
M_inv = np.linalg.inv(M_point)
print("M_inv:\n", M_inv)

# For each channel d, compute z_d = sum_c M_inv[d,c] (p_c - c_point[c])? Actually z = M^{-1}(p - c)
# So for each pixel, z = M_inv @ (p - c_point)
Z_pix = (P_pix - c_point[None, :]) @ M_inv.T  # (N_pix, 3)

# 4. Extract 1D horizontal and vertical slices from y and z for solving g.
# We'll use all rows and columns from all images.
slices_y = []
slices_z = []
pad = 5
g_len = 11
for i in range(n_img):
    for c in range(3):
        # Horizontal slices: each row
        for row in range(size):
            y_slice = y_imgs[i, c, row, :]  # length 64
            z_slice = Z_pix.reshape(n_img, size, size, 3)[i, row, :, c]  # length 64
            slices_y.append(y_slice)
            slices_z.append(z_slice)
        # Vertical slices: each column
        for col in range(size):
            y_slice = y_imgs[i, c, :, col]
            z_slice = Z_pix.reshape(n_img, size, size, 3)[i, :, col, c]
            slices_y.append(y_slice)
            slices_z.append(z_slice)

slices_y = np.array(slices_y)  # (N_slices, 64)
slices_z = np.array(slices_z)
print(f"Number of 1D slices: {slices_y.shape[0]}")

# 5. Set up least squares for symmetric g (6 parameters: center, pairs)
# For each slice, we want g * y_slice ≈ z_slice (with reflect padding).
# We'll build the convolution matrix for a given slice with reflect padding.
def conv_matrix_reflect(signal, g_len):
    """Return matrix H such that H @ g gives convolution of signal with g, reflect padding, output same length."""
    L = len(signal)
    padded = np.pad(signal, pad, mode='reflect')
    H = np.zeros((L, g_len))
    for j in range(L):
        H[j, :] = padded[j:j+g_len]  # because convolution flips g? Actually correlation: we want g * signal. For symmetric g, correlation = convolution.
    return H

# For symmetric g, we can reduce to 6 parameters: g0, g1, g2, g3, g4, g5
# where g[5]=g0, g[4]=g[6]=g1, g[3]=g[7]=g2, g[2]=g[8]=g3, g[1]=g[9]=g4, g[0]=g[10]=g5.
# So we can build matrix H_sym of shape (L, 6) by summing columns.
def conv_matrix_symmetric(signal):
    H_full = conv_matrix_reflect(signal, g_len)  # (L, 11)
    H_sym = np.zeros((H_full.shape[0], 6))
    H_sym[:, 0] = H_full[:, 5]  # center
    H_sym[:, 1] = H_full[:, 4] + H_full[:, 6]
    H_sym[:, 2] = H_full[:, 3] + H_full[:, 7]
    H_sym[:, 3] = H_full[:, 2] + H_full[:, 8]
    H_sym[:, 4] = H_full[:, 1] + H_full[:, 9]
    H_sym[:, 5] = H_full[:, 0] + H_full[:, 10]
    return H_sym

# Build large system
total_len = slices_y.shape[0] * size
H_big = np.zeros((total_len, 6))
z_big = np.zeros(total_len)
idx = 0
for s in range(slices_y.shape[0]):
    H_sym = conv_matrix_symmetric(slices_y[s])
    H_big[idx:idx+size, :] = H_sym
    z_big[idx:idx+size] = slices_z[s]
    idx += size

print("Solving least squares for g...")
# Solve with some regularization
reg = 0.1 * np.eye(6)
coeff_g, _, _, _ = np.linalg.lstsq(H_big.T @ H_big + reg, H_big.T @ z_big, rcond=None)
g_params = coeff_g
# Reconstruct full g
g = np.zeros(g_len)
g[5] = g_params[0]
g[4] = g[6] = g_params[1]
g[3] = g[7] = g_params[2]
g[2] = g[8] = g_params[3]
g[1] = g[9] = g_params[4]
g[0] = g[10] = g_params[5]
print("Optimized g:", g)
print("g sum:", g.sum())

# Check g * h
gh = np.convolve(g, h, mode='full')
center = len(gh)//2
print("(g*h) center:", gh[center])

# 6. Compute overall bias B for standardized space
# x_p_est = M_point (g * x_y) + B
# where B = 2 sum(g) M_point @ 1 + 4 c_point - 2
g_sum = g.sum()
ones = np.ones(3)
B = 2 * g_sum * (M_point @ ones) + 4 * c_point - 2
print("B:", B)

# 7. Absorb into conv1
conv1_w = W['conv1_w'].copy()
conv1_b = W['conv1_b'].copy()
G2 = np.outer(g, g)
new_conv1_w = np.zeros_like(conv1_w)
for j in range(32):
    for d in range(3):
        temp = np.zeros((3,5), dtype=np.float64)
        for c in range(3):
            temp += M_point[c, d] * conv1_w[j, c]
        full_conv = convolve(temp, G2, mode='full')  # (13,15) using scipy.signal.convolve2d? We'll use convolve2d
        # Actually, we imported convolve from scipy.signal? We have convolve2d. Let's use that.
        from scipy.signal import convolve2d
        full_conv = convolve2d(temp, G2, mode='full')
        new_conv1_w[j, d] = full_conv[5:8, 5:10]

new_conv1_b = conv1_b.copy()
for j in range(32):
    extra = 0.0
    for c in range(3):
        extra += B[c] * np.sum(conv1_w[j, c])
    new_conv1_b[j] += extra

print("new_conv1_w min max:", new_conv1_w.min(), new_conv1_w.max())
print("new_conv1_b min max:", new_conv1_b.min(), new_conv1_b.max())

# Save candidate10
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
np.savez('/work/candidate10.npz', **answer)
print("Saved candidate10.npz")
