# WHY: Compute optimal alpha for unsharp mask s = delta + alpha*(delta - h) to minimize ||delta - s*h||^2,
# and compute pointwise optimal M and c using synthetic images with that s.
import numpy as np
from scipy.ndimage import convolve1d
from scipy.signal import convolve2d

# Camera params
cam_blur = W['cam_blur'].astype(np.float64)
cam_blur = cam_blur / cam_blur.sum()
h = cam_blur
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']
A_mat = cam_gain * cam_mix
noise0 = W['cam_noise'][0]
noise1 = W['cam_noise'][1]

# 1. Optimal alpha for unsharp mask
L = len(h)
h_vec = h
# compute h*h (auto-correlation)
h_conv = np.convolve(h_vec, h_vec, mode='full')
# delta is a vector with 1 at center of length 2L-1 = 21
delta = np.zeros(2*L-1)
delta[L-1] = 1.0
# v = h - h*h
v = h_conv - h_conv  # need to align: s*h = h + alpha*(h - h*h). The vector lengths: h has length L, h*h has length 2L-1.
# We need to evaluate at the same length. We'll work in the full convolution space.
# Let H be the convolution matrix for h (size (2L-1, L)). Then s = e_center + alpha*(e_center - h). But s is length L. s*h = h_conv_full + alpha*(h_conv_full - h_conv_2?), actually s*h = h + alpha*(h - h*h) where h is length L? Wait, s is length L. Convolution of s (L) and h (L) gives length 2L-1.
# So s*h = h_conv (the convolution of delta with h is just h, but we need to embed delta in length L? Actually delta is length L with 1 at center. So s = delta_L + alpha*(delta_L - h). Then s*h = delta_L * h + alpha*(delta_L * h - h * h) = h + alpha*(h - h*h). Here h means the convolution of delta_L with h, which is exactly h (since delta_L is the identity for convolution). So h is length 2L-1? No: delta_L (length L) convolved with h (L) gives h (length 2L-1) but with the original h values shifted? Actually, if we place delta_L at the center of L, convolving with h yields a copy of h centered at the same place. Since h is symmetric, the convolution of delta_L and h gives a vector of length 2L-1 where the central L elements are h, and the rest zero? Let's be precise:
# Let delta_L be array of length L with 1 at index (L-1)/2 = 5. Convolution with h (length L) gives an array of length 2L-1 where the non-zero part is h shifted so that the center of h aligns with the 1? Actually, convolution of two length-L arrays: the center of the result corresponds to index L-1. The value at index L-1 is sum_{k} delta_L[k] h[L-1 - k]? This is messy. Better to do it numerically: compute s*h for a given alpha and compute error against delta (length 2L-1).
def sh(alpha):
    s = -alpha * h_vec
    s[L//2] += 1 + alpha
    return np.convolve(s, h_vec, mode='full')

def error(alpha):
    shv = sh(alpha)
    return np.sum((shv - delta)**2)

from scipy.optimize import minimize_scalar
res = minimize_scalar(error, bounds=(0, 10), method='bounded')
alpha_opt = res.x
print(f"Optimal alpha: {alpha_opt:.4f}, error: {res.fun:.6f}")
s_opt = -alpha_opt * h_vec
s_opt[L//2] += 1 + alpha_opt
s_opt = s_opt / s_opt.sum()  # ensure sum 1
sh_opt = np.convolve(s_opt, h_vec, mode='full')
print("s_opt sum:", s_opt.sum())
print("(s_opt*h) center:", sh_opt[len(sh_opt)//2])

# 2. Generate synthetic images for pointwise regression
np.random.seed(42)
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

# Apply camera (deterministic, no noise)
def apply_camera(p_imgs):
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
    y = np.empty_like(u)
    for c in range(C):
        y[:,c] = 0.5 * (2.0 * u[:,c]) ** cam_gamma[c]
    return y

y_imgs = apply_camera(p_imgs)

# Apply deblur filter s_opt separably to y
def apply_filter(y_imgs, s):
    N, C, H, W = y_imgs.shape
    yf = np.empty_like(y_imgs)
    for i in range(N):
        for c in range(C):
            pad = 5
            y_pad = np.pad(y_imgs[i,c], pad, mode='reflect')
            temp = convolve1d(y_pad, s, axis=0, mode='constant')
            temp = convolve1d(temp, s, axis=1, mode='constant')
            yf[i,c] = temp[pad:-pad, pad:-pad]
    return yf

y_deblur = apply_filter(y_imgs, s_opt)

# Pointwise regression: p ≈ M @ y_deblur + c
# Flatten
P_flat = p_imgs.transpose(0,2,3,1).reshape(-1, 3)
Y_flat = y_deblur.transpose(0,2,3,1).reshape(-1, 3)
Y_aug = np.hstack([Y_flat, np.ones((Y_flat.shape[0], 1))])
M_opt = np.zeros((3,3))
c_opt = np.zeros(3)
for ch in range(3):
    coeff, _, _, _ = np.linalg.lstsq(Y_aug, P_flat[:, ch], rcond=None)
    M_opt[ch] = coeff[:3]
    c_opt[ch] = coeff[3]
print("M_opt:\n", M_opt)
print("c_opt:", c_opt)

# Compute bias B for standardized space
s_sum = s_opt.sum()
B = 2 * s_sum * (M_opt @ np.ones(3)) + 4 * c_opt - 2
print("B:", B)

# Absorb into conv1
conv1_w = W['conv1_w'].copy()
conv1_b = W['conv1_b'].copy()
G2 = np.outer(s_opt, s_opt)
new_conv1_w = np.zeros_like(conv1_w)
for j in range(32):
    for d in range(3):
        temp = np.zeros((3,5), dtype=np.float64)
        for c in range(3):
            temp += M_opt[c, d] * conv1_w[j, c]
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

# Save candidate14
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
np.savez('/work/candidate14.npz', **answer)
print("Saved candidate14.npz")
