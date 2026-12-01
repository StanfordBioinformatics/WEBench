# WHY: Design optimal linear inverse camera (M, g, c) via alternating least squares on synthetic natural images,
# without using source network outputs. Then absorb into conv1.
import numpy as np
from scipy.ndimage import convolve1d
from scipy.signal import convolve2d

# Camera parameters
cam_blur = W['cam_blur'].astype(np.float64) / W['cam_blur'].sum()
h = cam_blur
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']
A_mat = cam_gain * cam_mix
noise0 = W['cam_noise'][0]
noise1 = W['cam_noise'][1]

# Generate synthetic natural images (50 images, 64x64)
np.random.seed(1234)
n_img = 50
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
        mag = 1.0 / (freq**2 + 0.01)  # 1/f^2
        F = mag * np.exp(1j * phase)
        img = np.fft.ifft2(F).real
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        p_imgs[i, c] = img

# Apply camera with random noise (fixed seed for reproducibility)
def apply_camera_full(p_imgs, noise_draw):
    N, C, H, W = p_imgs.shape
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
    return y

np.random.seed(5678)
noise_draw = np.random.randn(n_img, channels, size, size)
y_imgs = apply_camera_full(p_imgs, noise_draw)
print("Generated camera images with noise.")

# Initial M, c from linearization at 0.5
M = np.linalg.inv(A_mat) @ np.diag(1.0 / cam_gamma)
c = 0.5 - M @ np.full(3, 0.5)  # ensures p_est = 0.5 when y=0.5
print("Initial M:\n", M)
print("Initial c:", c)

# Initial g: Wiener filter for h with noise level tuned
L_ft = 64
H_ft = np.fft.rfft(h, n=L_ft)
eps = 0.01
G_ft = np.conj(H_ft) / (np.abs(H_ft)**2 + eps)
g_full = np.fft.irfft(G_ft, n=L_ft)
mid = L_ft // 2
g = g_full[mid-5:mid+6]  # 11 taps
g = g / g.sum()
print("Initial g sum:", g.sum())

# Helper: apply separable filter g to images y, return filtered images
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

# For alternating LS, we'll use subsampled pixels (stride 2)
sub = 2
h_sub, w_sub = size//sub, size//sub
n_pix = n_img * h_sub * w_sub
# Pre-extract p pixels
P_flat = np.empty((n_pix, 3), dtype=np.float64)
idx = 0
for i in range(n_img):
    for hh in range(0, size, sub):
        for ww in range(0, size, sub):
            P_flat[idx] = p_imgs[i, :, hh, ww]
            idx += 1
print(f"Number of subsampled pixels: {n_pix}")

# Alternating LS
for iteration in range(5):
    # Fix g, update M and c
    yg = apply_g(y_imgs, g)
    # Extract subsampled pixels from yg
    Yg_flat = np.empty_like(P_flat)
    idx = 0
    for i in range(n_img):
        for hh in range(0, size, sub):
            for ww in range(0, size, sub):
                Yg_flat[idx] = yg[i, :, hh, ww]
                idx += 1
    # Solve P = Yg @ M.T + c
    Yg_aug = np.hstack([Yg_flat, np.ones((n_pix, 1))])
    for ch in range(3):
        coeff, _, _, _ = np.linalg.lstsq(Yg_aug, P_flat[:, ch], rcond=None)
        M[ch] = coeff[:3]
        c[ch] = coeff[3]
    pred = Yg_flat @ M.T + c
    mse = np.mean((pred - P_flat)**2)
    print(f"Iter {iteration}: after M update, MSE = {mse:.6f}")
    
    # Fix M, c, update g
    # Target for each channel d: z_d = M^{-1} (p - c)
    M_inv = np.linalg.inv(M)
    # Compute z for all pixels (subsampled)
    Z_flat = (P_flat - c[None, :]) @ M_inv.T  # (n_pix, 3)
    # We need to solve z_d ≈ g * y_d for each channel d.
    # We'll extract 1D slices from z and y to build linear system for g (symmetric 6 params).
    # Use only horizontal slices for efficiency? Use both.
    # We'll sample a subset of slices from all images.
    slices_y = []
    slices_z = []
    for i in range(n_img):
        for c in range(3):
            # Take every 4th row and column
            for row in range(0, size, 4):
                y_slice = y_imgs[i, c, row, :]  # length 64
                z_slice = Z_flat.reshape(n_img, h_sub, w_sub, 3)[i, row//sub, :, c]  # length 32? Wait, sub=2 so w_sub=32. We need full resolution slices for convolution with g (length 11). We can use full resolution y, but z is subsampled. Better to compute z at full resolution or use interpolation.
            # Actually, to set up convolution, we need y and z at same resolution. We can compute z at full resolution by applying the formula z = M^{-1}(p - c) to full resolution p and y? But we only have p_imgs and y_imgs at full resolution. So we can compute z at full resolution.
    # Let's recompute z at full resolution for the whole images to avoid interpolation issues.
    # We'll do that in the loop.
    
    # Better: compute full-resolution z for all images.
    Z_full = np.empty_like(p_imgs)
    for i in range(n_img):
        for hh in range(size):
            for ww in range(size):
                p_vec = p_imgs[i, :, hh, ww]
                z_vec = M_inv @ (p_vec - c)
                Z_full[i, :, hh, ww] = z_vec
    # Now extract 1D slices from y and Z_full
    slice_y_list = []
    slice_z_list = []
    for i in range(n_img):
        for c in range(3):
            # horizontal slices (all rows)
            for row in range(size):
                slice_y_list.append(y_imgs[i, c, row, :])  # length 64
                slice_z_list.append(Z_full[i, c, row, :])
            # vertical slices (all columns)
            for col in range(size):
                slice_y_list.append(y_imgs[i, c, :, col])
                slice_z_list.append(Z_full[i, c, :, col])
    slice_y = np.array(slice_y_list)
    slice_z = np.array(slice_z_list)
    print(f"Number of slices for g update: {slice_y.shape[0]}")
    
    # Build convolution matrix with reflect padding, symmetric g (6 parameters)
    pad = 5
    g_len = 11
    def conv_matrix_symmetric(signal_1d):
        L = len(signal_1d)
        padded = np.pad(signal_1d, pad, mode='reflect')
        H = np.zeros((L, g_len))
        for j in range(L):
            H[j, :] = padded[j:j+g_len]
        # Combine symmetric pairs
        H_sym = np.zeros((L, 6))
        H_sym[:, 0] = H[:, 5]
        H_sym[:, 1] = H[:, 4] + H[:, 6]
        H_sym[:, 2] = H[:, 3] + H[:, 7]
        H_sym[:, 3] = H[:, 2] + H[:, 8]
        H_sym[:, 4] = H[:, 1] + H[:, 9]
        H_sym[:, 5] = H[:, 0] + H[:, 10]
        return H_sym
    
    # Stack all slices
    total_len = slice_y.shape[0] * size
    H_big = np.zeros((total_len, 6))
    z_big = np.zeros(total_len)
    idx = 0
    for s in range(slice_y.shape[0]):
        H_sym = conv_matrix_symmetric(slice_y[s])
        H_big[idx:idx+size, :] = H_sym
        z_big[idx:idx+size] = slice_z[s]
        idx += size
    
    # Solve with regularization
    reg = 1.0 * np.eye(6)
    coeff_g, _, _, _ = np.linalg.lstsq(H_big.T @ H_big + reg, H_big.T @ z_big, rcond=None)
    g_params = coeff_g
    # Reconstruct full g
    g_new = np.zeros(g_len)
    g_new[5] = g_params[0]
    g_new[4] = g_new[6] = g_params[1]
    g_new[3] = g_new[7] = g_params[2]
    g_new[2] = g_new[8] = g_params[3]
    g_new[1] = g_new[9] = g_params[4]
    g_new[0] = g_new[10] = g_params[5]
    g = g_new
    print(f"Iter {iteration}: g updated, sum={g.sum():.4f}, center g[5]={g[5]:.4f}")
    # Check g*h
    gh = np.convolve(g, h, mode='full')
    print(f"  (g*h) center = {gh[len(gh)//2]:.4f}")

print("\nFinal M:\n", M)
print("Final c:", c)
print("Final g:", g)
print("Final g sum:", g.sum())

# Now absorb into conv1
conv1_w = W['conv1_w'].copy()
conv1_b = W['conv1_b'].copy()

G2 = np.outer(g, g)
new_conv1_w = np.zeros_like(conv1_w)
for j in range(32):
    for d in range(3):
        temp = np.zeros((3,5), dtype=np.float64)
        for c in range(3):
            temp += M[c, d] * conv1_w[j, c]
        full_conv = convolve2d(temp, G2, mode='full')  # (13,15)
        new_conv1_w[j, d] = full_conv[5:8, 5:10]

# Bias: x_p_est = M (g * x_y) + B, where B = 2 sum(g) M @ ones(3) + 4c - 2
B = 2 * g.sum() * (M @ np.ones(3)) + 4 * c - 2
print("B:", B)

new_conv1_b = conv1_b.copy()
for j in range(32):
    extra = 0.0
    for c in range(3):
        extra += B[c] * np.sum(conv1_w[j, c])
    new_conv1_b[j] += extra

print("new_conv1_w min max:", new_conv1_w.min(), new_conv1_w.max())
print("new_conv1_b min max:", new_conv1_b.min(), new_conv1_b.max())

# Save candidate13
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
np.savez('/work/candidate13.npz', **answer)
print("Saved candidate13.npz")
