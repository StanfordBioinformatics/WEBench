# WHY: Create candidate16 with improved M, c from regression (with noise) and g from regularized slice regression.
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

# 1. M_point and c_point from previous regression on noisy samples (candidate10)
M_point = np.array([[ 7.32224372, -0.28425189, -0.7721928 ],
                    [-0.74413268,  4.18972162, -0.50996863],
                    [ 0.07844695, -0.54434933,  5.16069809]])
c_point = np.array([-2.63233101, -0.96305484, -1.84465725])
print("Using M_point from regression.")

# 2. Generate synthetic natural images with noise for slice regression
np.random.seed(1234)
n_img = 30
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
        mag = 1.0 / (freq**2 + 0.01)
        F = mag * np.exp(1j * phase)
        img = np.fft.ifft2(F).real
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        p_imgs[i, c] = img

def apply_camera(p_imgs, noise_draw):
    N, C, H, W = p_imgs.shape
    b = np.empty_like(p_imgs)
    for i in range(N):
        for c in range(C):
            pad = 5
            p_pad = np.pad(p_imgs[i,c], pad, mode='reflect')
            temp = convolve1d(p_pad, h, axis=0, mode='constant')
            temp = convolve1d(temp, h, axis=1, mode='constant')
            b[i,c] = temp[pad:-pad, pad:-pad]
    b_centered = b - 0.5
    b_flat = b_centered.transpose(0,2,3,1).reshape(-1,3)
    u_flat = b_flat @ A_mat.T + 0.5
    u = u_flat.reshape(N, H, W, 3).transpose(0,3,1,2)
    noise_std = np.sqrt(noise0**2 + noise1**2 * u)
    v = np.clip(u + noise_draw * noise_std, 0.0, 1.0)
    y = np.empty_like(v)
    for c in range(C):
        y[:,c] = 0.5 * (2.0 * v[:,c]) ** cam_gamma[c]
    return y

np.random.seed(1111)
noise_draw = np.random.randn(n_img, channels, size, size)
y_imgs = apply_camera(p_imgs, noise_draw)

# 3. Compute target z = M_point^{-1} (p - c_point)
M_inv = np.linalg.inv(M_point)
Z_full = np.empty_like(p_imgs)
for i in range(n_img):
    for hh in range(size):
        for ww in range(size):
            p_vec = p_imgs[i, :, hh, ww]
            z_vec = M_inv @ (p_vec - c_point)
            Z_full[i, :, hh, ww] = z_vec

# 4. Collect slices for g estimation
slice_y_list = []
slice_z_list = []
for i in range(n_img):
    for ch in range(3):
        # all rows
        for row in range(size):
            slice_y_list.append(y_imgs[i, ch, row, :])
            slice_z_list.append(Z_full[i, ch, row, :])
        # all columns
        for col in range(size):
            slice_y_list.append(y_imgs[i, ch, :, col])
            slice_z_list.append(Z_full[i, ch, :, col])
slice_y = np.array(slice_y_list)  # (N_slices, 64)
slice_z = np.array(slice_z_list)
N_slices = slice_y.shape[0]
print(f"Total slices: {N_slices}")

# Build symmetric convolution matrix and solve with strong regularization
g_len = 11
pad = 5
def conv_matrix_sym(signal_1d):
    L = len(signal_1d)
    padded = np.pad(signal_1d, pad, mode='reflect')
    H = np.zeros((L, g_len))
    for j in range(L):
        H[j, :] = padded[j:j+g_len]
    H_sym = np.zeros((L, 6))
    H_sym[:, 0] = H[:, 5]
    H_sym[:, 1] = H[:, 4] + H[:, 6]
    H_sym[:, 2] = H[:, 3] + H[:, 7]
    H_sym[:, 3] = H[:, 2] + H[:, 8]
    H_sym[:, 4] = H[:, 1] + H[:, 9]
    H_sym[:, 5] = H[:, 0] + H[:, 10]
    return H_sym

# Use every 4th slice to reduce size
step = 4
total_slices = N_slices // step
total_len = total_slices * size
H_big = np.zeros((total_len, 6))
z_big = np.zeros(total_len)
idx = 0
for s in range(0, N_slices, step):
    H_sym = conv_matrix_sym(slice_y[s])
    H_big[idx:idx+size, :] = H_sym
    z_big[idx:idx+size] = slice_z[s]
    idx += size

# Solve with stronger regularization
reg = 5.0 * np.eye(6)  # increased regularization
coeff_g, _, _, _ = np.linalg.lstsq(H_big.T @ H_big + reg, H_big.T @ z_big, rcond=None)
g = np.zeros(g_len)
g[5] = coeff_g[0]
g[4] = g[6] = coeff_g[1]
g[3] = g[7] = coeff_g[2]
g[2] = g[8] = coeff_g[3]
g[1] = g[9] = coeff_g[4]
g[0] = g[10] = coeff_g[5]
print("g from slice regression:")
print("g:", g)
print("g sum:", g.sum())
gh = np.convolve(g, h, mode='full')
print("(g*h) center:", gh[len(gh)//2])

# Normalize g to sum 1
g = g / g.sum()
print("g normalized sum:", g.sum())

# 5. Compute bias B
# B = 2 * sum(g) * (M_point @ ones(3)) + 4 * c_point - 2
B = 2 * g.sum() * (M_point @ np.ones(3)) + 4 * c_point - 2
print("B:", B)

# 6. Absorb into conv1
conv1_w = W['conv1_w'].copy()
conv1_b = W['conv1_b'].copy()
G2 = np.outer(g, g)
new_conv1_w = np.zeros_like(conv1_w)
for j in range(32):
    for d in range(3):
        temp = np.zeros((3,5), dtype=np.float64)
        for c in range(3):
            temp += M_point[c, d] * conv1_w[j, c]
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

# Save candidate16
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
np.savez('/work/candidate16.npz', **answer)
print("Saved candidate16.npz")
