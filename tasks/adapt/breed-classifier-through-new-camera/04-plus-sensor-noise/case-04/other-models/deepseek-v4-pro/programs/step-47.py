# WHY: Compute the mean of x_y under the assumed image distribution to correct conv1 bias.
import numpy as np
from scipy.ndimage import convolve1d

# Camera parameters
cam_blur = W['cam_blur']
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']
cam_noise = W['cam_noise']

def apply_camera(p, noise=None):
    b = np.zeros_like(p)
    for c in range(3):
        temp = convolve1d(p[c], cam_blur, axis=0, mode='reflect')
        b[c] = convolve1d(temp, cam_blur, axis=1, mode='reflect')
    A = cam_gain * cam_mix
    b_flat = b.reshape(3, -1)
    u_flat = 0.5 + A @ (b_flat - 0.5)
    u = u_flat.reshape(3, 64, 64)
    if noise is None:
        noise = np.zeros_like(u)
    v = np.clip(u + noise * np.sqrt(cam_noise[0]**2 + cam_noise[1]**2 * u), 0, 1)
    y = 0.5 * (2 * v) ** cam_gamma.reshape(3,1,1)
    return y

# Generate images from power spectrum model
N_samples = 500
N_img = 64
freqs_1d = np.fft.fftfreq(N_img)
fy, fx = np.meshgrid(freqs_1d, freqs_1d, indexing='ij')
f = np.sqrt(fy**2 + fx**2)
f0 = 0.05
S = 1.0 / (f**2 + f0**2)
S = S / (np.sum(S) / N_img**2)  # variance 1
sqrt_S = np.sqrt(S)

# For each sample, generate white noise, filter, and scale to have variance var_xp per channel, then add mean 0.
# Actually, x_p has mean 0 and variance var_xp = 1.33. But the power spectrum S gives spatial correlation; we also need cross-channel correlation.
C_xp = 1.33 * np.array([[1.0, 0.9, 0.9],
                         [0.9, 1.0, 0.9],
                         [0.9, 0.9, 1.0]])
L = np.linalg.cholesky(C_xp)  # 3x3

mean_y_std = np.zeros(3)
np.random.seed(123)
for i in range(N_samples):
    # Generate 3-channel spatially correlated noise
    x_p = np.zeros((3, N_img, N_img))
    for c in range(3):
        noise = np.random.randn(N_img, N_img)
        noise_fft = np.fft.fft2(noise)
        img_fft = noise_fft * sqrt_S
        img = np.fft.ifft2(img_fft).real
        x_p[c] = img
    # Apply channel correlation
    x_p_flat = x_p.reshape(3, -1)
    x_p_flat = L @ x_p_flat  # mix channels
    x_p = x_p_flat.reshape(3, N_img, N_img)
    # Convert to [0,1] image: v = 0.5 + 0.25 * x_p, clip to [0,1]
    v = 0.5 + 0.25 * x_p
    v = np.clip(v, 0, 1)
    # Apply camera with zero noise
    y = apply_camera(v, noise=None)
    # Standardize: x_y = (y - 0.5)/0.25
    x_y = (y - 0.5) / 0.25
    mean_y_std += np.mean(x_y, axis=(1,2))
mean_y_std /= N_samples
print("Mean of x_y (standardized camera image):", mean_y_std)

# Now adjust conv1_b
old_conv1_w = W['conv1_w']
old_conv1_b = W['conv1_b']
# Use the new weights from candidate_opt_linear
new_w = np.load('/work/candidate_opt_linear.npz')['conv1_w']
# Compute sum over spatial dimensions for each output channel and input channel
S_new = np.sum(new_w, axis=(2,3))  # shape (32, 3)
# Additional bias correction: subtract mean contribution
# For output o, delta_b = - sum_c mean_y_std[c] * S_new[o,c]
delta_b = - S_new @ mean_y_std
new_b = old_conv1_b + delta_b
print("delta_b max abs:", np.max(np.abs(delta_b)))
print("new_b max abs:", np.max(np.abs(new_b)))

# Save updated candidate
candidate = {}
for name in W.keys():
    if name.startswith('cam_'):
        continue
    if name == 'conv1_w':
        candidate[name] = new_w
    elif name == 'conv1_b':
        candidate[name] = new_b
    else:
        candidate[name] = W[name].copy()

np.savez('/work/candidate_opt_linear2.npz', **candidate)
print("Saved candidate_opt_linear2.npz")
