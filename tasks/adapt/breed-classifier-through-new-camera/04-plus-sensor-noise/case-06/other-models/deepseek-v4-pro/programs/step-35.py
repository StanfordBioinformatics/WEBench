# WHY: Design candidate8 with constrained g (sum=1) via optimization on synthetic images.
# Use parameterization with softmax to ensure sum=1 and non-negative? Actually, g can be negative.
# We'll optimize g of length 11 with constraint sum=1 by solving for M and b given g, then use gradient on g via least squares.
# Alternatively, we can use a simple Wiener filter with noise variance tuned on synthetic data.
# Let's do a grid search over regularization eps for Wiener filter, and pick the one that minimizes MSE between p and M(g*y)+b.
import numpy as np
from scipy.ndimage import convolve1d
from scipy.signal import convolve2d

# Load source weights (for later absorption)
conv1_w = W['conv1_w'].copy()
conv1_b = W['conv1_b'].copy()
# ... etc will be loaded later

# Camera params
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']
cam_blur = W['cam_blur'] / W['cam_blur'].sum()
h = cam_blur.astype(np.float64)
A_mat = cam_gain * cam_mix

# Generate synthetic images (use same 50 images as before? we'll regenerate for speed)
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
        mag = 1.0 / (freq**2 + 0.01)
        F = mag * np.exp(1j * phase)
        img = np.fft.ifft2(F).real
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        p_imgs[i, c] = img

# Apply camera (no noise)
def apply_camera(p_imgs):
    N, C, H, W = p_imgs.shape
    y = np.empty_like(p_imgs)
    for i in range(N):
        b = np.empty_like(p_imgs[i])
        for c in range(C):
            pad = 5
            p_pad = np.pad(p_imgs[i,c], pad, mode='reflect')
            temp = convolve1d(p_pad, h, axis=0, mode='constant')
            temp = convolve1d(temp, h, axis=1, mode='constant')
            b[c] = temp[pad:-pad, pad:-pad]
        b_centered = b - 0.5
        b_flat = b_centered.transpose(1,2,0).reshape(-1,3)
        u_flat = b_flat @ A_mat.T + 0.5
        u = u_flat.reshape(H, W, 3).transpose(2,0,1)
        for c in range(C):
            y[i,c] = 0.5 * (2.0 * u[c]) ** cam_gamma[c]
    return y

y_imgs = apply_camera(p_imgs)

# Flatten for regression (subsample 4)
sub = 4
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

# Function to compute g via Wiener given eps
def wiener_g(eps):
    L_ft = 64
    H_ft = np.fft.rfft(h, n=L_ft)
    G_ft = np.conj(H_ft) / (np.abs(H_ft)**2 + eps)
    g_full = np.fft.irfft(G_ft, n=L_ft)
    mid = L_ft // 2
    g = g_full[mid-5:mid+6]
    return g

# Function to apply g to y_imgs and extract subsampled pixels
def apply_g_and_extract(y_imgs, g):
    N, C, H, W = y_imgs.shape
    yg_flat = np.empty_like(P_flat)
    idx = 0
    for i in range(N):
        for c in range(C):
            # we can convolve whole image at once? We'll convolve each channel separately.
            pass
    # Actually, we need to do per image per channel convolution.
    yg = np.empty_like(y_imgs)
    for i in range(N):
        for c in range(C):
            pad = 5
            y_pad = np.pad(y_imgs[i,c], pad, mode='reflect')
            temp = convolve1d(y_pad, g, axis=0, mode='constant')
            temp = convolve1d(temp, g, axis=1, mode='constant')
            yg[i,c] = temp[pad:-pad, pad:-pad]
    idx = 0
    for i in range(N):
        for hh in range(0, H, sub):
            for ww in range(0, W, sub):
                yg_flat[idx] = yg[i, :, hh, ww]
                idx += 1
    return yg_flat

# Search eps
best_eps = None
best_mse = np.inf
best_M = None
best_b = None
best_g = None
for eps in np.logspace(-4, -1, 20):
    g = wiener_g(eps)
    g = g / g.sum()  # ensure sum 1
    yg_flat = apply_g_and_extract(y_imgs, g)
    # Solve M, b
    M = np.zeros((3,3))
    b = np.zeros(3)
    for c in range(3):
        A_ls = np.hstack([yg_flat, np.ones((n_pix, 1))])
        coeff, _, _, _ = np.linalg.lstsq(A_ls, P_flat[:, c], rcond=None)
        M[c] = coeff[:3]
        b[c] = coeff[3]
    pred = yg_flat @ M.T + b
    mse = np.mean((pred - P_flat)**2)
    if mse < best_mse:
        best_mse = mse
        best_eps = eps
        best_M = M
        best_b = b
        best_g = g
    print(f"eps={eps:.2e}, mse={mse:.6f}")

print(f"Best eps={best_eps:.2e}, mse={best_mse:.6f}")
print("g:", best_g)
print("M:\n", best_M)
print("b:", best_b)

# Now absorb into conv1
G2 = np.outer(best_g, best_g)
new_conv1_w = np.zeros_like(conv1_w)
for j in range(32):
    for d in range(3):
        temp = np.zeros((3,5), dtype=np.float64)
        for c in range(3):
            temp += best_M[c, d] * conv1_w[j, c]
        full_conv = convolve2d(temp, G2, mode='full')
        new_conv1_w[j, d] = full_conv[5:8, 5:10]

# Bias: B = 2 * g_sum * (M @ ones(3)) + 4*b - 2, but g_sum=1 so B = 2 M@1 + 4b - 2
ones = np.ones(3)
B = 2 * (best_M @ ones) + 4 * best_b - 2
print("B:", B)

new_conv1_b = conv1_b.copy()
for j in range(32):
    extra = 0.0
    for c in range(3):
        extra += B[c] * np.sum(conv1_w[j, c])
    new_conv1_b[j] += extra

print("new_conv1_w min max:", new_conv1_w.min(), new_conv1_w.max())
print("new_conv1_b min max:", new_conv1_b.min(), new_conv1_b.max())

# Save candidate8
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
np.savez('/work/candidate8.npz', **answer)
print("Saved candidate8.npz")
