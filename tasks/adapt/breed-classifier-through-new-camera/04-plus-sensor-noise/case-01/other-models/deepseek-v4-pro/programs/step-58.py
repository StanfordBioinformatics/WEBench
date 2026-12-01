# WHY: Generate natural-like images using 1/f^2 power spectrum, and compute optimal conv1 filters via least squares to match source conv1 outputs.
import numpy as np
from numpy.fft import fft2, ifft2, fftfreq
from scipy.signal import correlate2d
import warnings
warnings.filterwarnings('ignore')

# Source conv1 weights
conv1_w_src = W['conv1_w']  # (32, 3, 3, 5)
conv1_b_src = W['conv1_b']  # (32,)
cam_blur = W['cam_blur']
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']
cam_noise = W['cam_noise']

H, W_img = 64, 64

# 1. Generate prior: 1/f^2 power spectrum, per channel independent.
def generate_power_law(shape, alpha=1.0, seed=0):
    rng = np.random.RandomState(seed)
    f_h = fftfreq(shape[0])
    f_w = fftfreq(shape[1])
    fx, fy = np.meshgrid(f_w, f_h)
    f_r = np.sqrt(fx**2 + fy**2)
    f_r[0,0] = 1e-6
    spectrum = 1.0 / (f_r ** (2*alpha))  # 1/f^(2alpha) for power spectrum
    # Normalize to have variance 1 in spatial domain
    noise = rng.randn(*shape) + 1j * rng.randn(*shape)
    noise_ft = noise * np.sqrt(spectrum)
    img = ifft2(noise_ft).real
    # Normalize variance to 1
    img = img / np.std(img)
    return img

# We'll generate N images of size 64x64 per channel.
N = 500
sigma_p_sq = 0.4337040060077052  # from earlier estimate
x_p_list = []
x_y_list = []
for seed in range(N):
    img_p = np.zeros((3, H, W_img), dtype=np.float64)
    for c in range(3):
        img_p[c] = generate_power_law((H, W_img), alpha=1.0, seed=seed*3+c) * np.sqrt(sigma_p_sq)
    # Clip to keep p in [0,1]? p = x_p/4 + 0.5. x_p is around [-2,2]. Clip p to [0,1].
    p = img_p / 4.0 + 0.5
    p = np.clip(p, 0, 1)
    # Apply camera
    def apply_blur(ch, kernel):
        klen = len(kernel)
        pad = klen // 2
        ch_pad = np.pad(ch, ((pad, pad), (pad, pad)), mode='reflect')
        out = np.zeros_like(ch)
        for i in range(H):
            for j in range(W_img):
                patch = ch_pad[i:i+klen, j:j+klen]
                out[i, j] = np.sum(patch * kernel[:, None])  # height blur
        # Actually, the camera applies blur separably: first along height, then along width.
        # Let's do it correctly.
        return out
    # We'll use the separable implementation from before.
    def apply_blur_separable(ch, kernel):
        klen = len(kernel)
        pad = klen // 2
        # along height
        ch_pad_h = np.pad(ch, ((pad, pad), (0, 0)), mode='reflect')
        out_h = np.zeros_like(ch)
        for i in range(H):
            out_h[i, :] = np.sum(ch_pad_h[i:i+klen, :] * kernel[:, None], axis=0)
        # along width
        ch_pad_w = np.pad(out_h, ((0, 0), (pad, pad)), mode='reflect')
        out = np.zeros_like(ch)
        for j in range(W_img):
            out[:, j] = np.sum(ch_pad_w[:, j:j+klen] * kernel[None, :], axis=1)
        return out
    b = np.empty_like(p)
    for c in range(3):
        b[c] = apply_blur_separable(p[c], cam_blur)
    b_flat = b.reshape(3, -1)
    u_flat = 0.5 + cam_gain * (cam_mix @ (b_flat - 0.5))
    u = u_flat.reshape(3, H, W_img)
    v = np.clip(u, 0, 1)
    y = 0.5 * (2 * v) ** cam_gamma.reshape(3, 1, 1)
    x_p = img_p  # this is the standardized original
    x_y = (y - 0.5) / 0.25
    x_p_list.append(x_p)
    x_y_list.append(x_y)

x_p_arr = np.array(x_p_list)  # (N, 3, 64, 64)
x_y_arr = np.array(x_y_list)

print("Generated", N, "images.")
print("x_p var per channel:", np.var(x_p_arr, axis=(0,2,3)))
print("x_y var per channel:", np.var(x_y_arr, axis=(0,2,3)))
