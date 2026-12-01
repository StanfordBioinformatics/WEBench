# WHY: Compute the variance reduction factor of the camera for natural-image-like inputs, to determine appropriate scaling.
import numpy as np

# We already have x_y_samples from the previous block (5000 samples with sigma_p_sq=0.4337). Let's compute variance.
# But that block is gone. We'll regenerate quickly.
cam_blur = W['cam_blur']
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']
H, W_img = 64, 64

# Estimate sigma_p_sq from source conv1
conv1_w = W['conv1_w']
norms_sq = np.sum(conv1_w.reshape(32, -1)**2, axis=1)
sigma_p_sq = 1.0 / np.mean(norms_sq)
print("sigma_p_sq:", sigma_p_sq)

# Generate samples from this prior
np.random.seed(888)
n_samples = 2000
x_p_samples = np.random.randn(n_samples, 3, H, W_img).astype(np.float64) * np.sqrt(sigma_p_sq)
p_samples = x_p_samples / 4.0 + 0.5
p_samples = np.clip(p_samples, 0, 1)

def apply_blur(ch, kernel):
    klen = len(kernel)
    pad = klen // 2
    ch_pad_h = np.pad(ch, ((pad, pad), (0, 0)), mode='reflect')
    out_h = np.zeros_like(ch)
    for i in range(H):
        out_h[i, :] = np.sum(ch_pad_h[i:i+klen, :] * kernel[:, None], axis=0)
    out_h_pad_w = np.pad(out_h, ((0, 0), (pad, pad)), mode='reflect')
    out = np.zeros_like(ch)
    for j in range(W_img):
        out[:, j] = np.sum(out_h_pad_w[:, j:j+klen] * kernel[None, :], axis=1)
    return out

def camera_process(p):
    b = np.empty_like(p)
    for c in range(3):
        b[c] = apply_blur(p[c], cam_blur)
    b_flat = b.reshape(3, -1)
    u_flat = 0.5 + cam_gain * (cam_mix @ (b_flat - 0.5))
    u = u_flat.reshape(3, H, W_img)
    v = np.clip(u, 0, 1)
    y = 0.5 * (2 * v) ** cam_gamma.reshape(3, 1, 1)
    return y

y_samples = np.empty_like(p_samples)
for i in range(n_samples):
    y_samples[i] = camera_process(p_samples[i])
x_y_samples = (y_samples - 0.5) / 0.25

var_x_p = np.var(x_p_samples, axis=(0,2,3))
var_x_y = np.var(x_y_samples, axis=(0,2,3))
print("Var x_p per channel:", var_x_p)
print("Var x_y per channel:", var_x_y)
print("Ratio x_y / x_p:", var_x_y / var_x_p)

# The scaling factor needed to restore variance: multiply x_y by sqrt(var_x_p / var_x_y) per channel.
scales = np.sqrt(var_x_p / var_x_y)
print("Scales:", scales)

# So we can multiply the input by a diagonal matrix D = diag(scales) to roughly restore the variance.
# Then we set new_conv1_w = old_conv1_w ∘ D, and new_conv1_b = old_conv1_b? But also we need to consider the mean shift.
# Compute mean of x_y
mu_x_y = np.mean(x_y_samples, axis=(0,2,3))
print("Mean x_y per channel:", mu_x_y)
# The mean is close to 0, so no bias shift needed.
