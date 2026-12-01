# WHY: Compute optimal conv1 kernels that approximate the Wiener inverse filter, and adjust biases of subsequent layers via moment matching.
import numpy as np
from scipy.signal import correlate2d, convolve2d
from numpy.fft import fft2, ifft2, fftfreq
import warnings
warnings.filterwarnings('ignore')

# Source weights
conv1_w_src = W['conv1_w']  # (32, 3, 3, 5)
conv1_b_src = W['conv1_b']  # (32,)
conv2_w_src = W['conv2_w']  # (64, 32, 5, 3)
conv2_b_src = W['conv2_b']  # (64,)
conv3_w_src = W['conv3_w']  # (96, 64, 3, 3)
conv3_b_src = W['conv3_b']
conv4_w_src = W['conv4_w']  # (96, 24, 3, 3)  groups=4
conv4_b_src = W['conv4_b']
conv5_w_src = W['conv5_w']  # (128, 96, 1, 7)
conv5_b_src = W['conv5_b']
conv6_w_src = W['conv6_w']  # (128, 128, 7, 1)
conv6_b_src = W['conv6_b']
attn_q_src = W['attn_q']
fc1_w_src = W['fc1_w']
fc1_b_src = W['fc1_b']
fc2_w_src = W['fc2_w']
fc2_b_src = W['fc2_b']

cam_blur = W['cam_blur']
cam_mix = W['cam_mix']
cam_gain = W['cam_gain'][0]
cam_gamma = W['cam_gamma']
cam_noise = W['cam_noise']

# 1. Estimate input variance sigma_p^2 from source conv1.
# For white noise input with variance sigma_p^2, the output variance of channel o is sigma_p^2 * ||w_o||_F^2.
# After BN folding, the variance should be 1. So sigma_p^2 = 1 / mean(||w_o||_F^2).
norms_sq = np.sum(conv1_w_src.reshape(32, -1)**2, axis=1)
sigma_p_sq = 1.0 / np.mean(norms_sq)
print("sigma_p^2:", sigma_p_sq)

# 2. Sample from the prior to estimate statistics of x_y.
# We'll generate samples from N(0, sigma_p_sq * I) in pixel space, convert to p (clip to [0,1]), apply camera, and collect x_y.
np.random.seed(777)
n_samples = 2000
H, W_img = 64, 64
x_p_samples = np.random.randn(n_samples, 3, H, W_img).astype(np.float64) * np.sqrt(sigma_p_sq)
p_samples = x_p_samples / 4.0 + 0.5
p_samples = np.clip(p_samples, 0, 1)

# Camera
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

def camera_process(p, noise=None):
    b = np.empty_like(p)
    for c in range(3):
        b[c] = apply_blur(p[c], cam_blur)
    b_flat = b.reshape(3, -1)
    u_flat = 0.5 + cam_gain * (cam_mix @ (b_flat - 0.5))
    u = u_flat.reshape(3, H, W_img)
    if noise is None:
        v = u
    else:
        noise_std = np.sqrt(cam_noise[0]**2 + cam_noise[1]**2 * u)
        v = u + noise_std * noise
    v = np.clip(v, 0, 1)
    y = 0.5 * (2 * v) ** cam_gamma.reshape(3, 1, 1)
    return y

y_samples = np.empty_like(p_samples)
for i in range(n_samples):
    y_samples[i] = camera_process(p_samples[i], noise=None)

x_y_samples = (y_samples - 0.5) / 0.25  # (n, 3, 64, 64)

# Compute mean of x_y
mu_y = np.mean(x_y_samples, axis=0)  # (3, 64, 64)
print("mu_y mean per channel:", mu_y.mean(axis=(1,2)))

# Compute power spectrum of x_y (average over channels and samples)
# We'll compute per-channel FFT and average squared magnitude.
# We need cross-spectra between channels as well for Wiener filter.
# For simplicity, we'll compute auto-spectra for each channel and assume cross-spectra are small (channels are somewhat independent after camera?).
# Actually, cam_mix introduces correlation, so we need full 3x3 spectral matrix.
# We'll compute the full 3x3 cross-spectral matrix S_yy(f) for each frequency.
# To save memory, we can compute it using FFT.

# Center the data
x_y_centered = x_y_samples - mu_y[None, :, :, :]

# Compute FFT along spatial dimensions
fft_y = np.fft.fft2(x_y_centered, axes=(2,3))  # (n, 3, 64, 64)

# Compute cross-spectral matrix S_yy[f_x, f_y] = E[ Y(f) Y(f)^H ] (3x3)
# Average over samples
S_yy = np.zeros((H, W_img, 3, 3), dtype=complex)
for i in range(3):
    for j in range(3):
        cross = fft_y[:, i, :, :] * np.conj(fft_y[:, j, :, :])
        S_yy[:, :, i, j] = np.mean(cross, axis=0)

# For the prior x_p, the spectrum is white: S_xx(f) = sigma_p_sq * I_3 (assuming independent channels).
# But we also need cross-spectra between x_p and x_y for Wiener filter? Actually, the Wiener filter to estimate x_p from x_y is G = S_xy S_yy^{-1}, where S_xy is the cross-spectrum between x_p and x_y. Since we have the camera function, we can compute S_xy by generating paired samples (x_p, x_y) and averaging x_p * conj(y). Let's do that.
# We already have x_p_samples and x_y_samples.
x_p_centered = x_p_samples  # mean of x_p is 0
fft_x = np.fft.fft2(x_p_centered, axes=(2,3))
# S_xy[f] = E[ X(f) Y(f)^H ]
S_xy = np.zeros((H, W_img, 3, 3), dtype=complex)
for i in range(3):
    for j in range(3):
        cross = fft_x[:, i, :, :] * np.conj(fft_y[:, j, :, :])
        S_xy[:, :, i, j] = np.mean(cross, axis=0)

# Wiener filter: G(f) = S_xy(f) S_yy(f)^{-1}  (3x3 matrix per frequency)
# Add small regularization to S_yy for invertibility.
eps = 1e-6
G = np.zeros((H, W_img, 3, 3), dtype=complex)
for fx in range(H):
    for fy in range(W_img):
        S_yy_mat = S_yy[fx, fy] + eps * np.eye(3)
        S_xy_mat = S_xy[fx, fy]
        G[fx, fy] = S_xy_mat @ np.linalg.inv(S_yy_mat)

# 3. Compute target frequency response for new conv1.
# The new conv1 should map x_y to something that approximates the source conv1's output for x_p.
# In frequency domain, source conv1 output for channel o is: O_s[o](f) = sum_i W_s[o,i](f) X_p[i](f).
# We want new conv1 output: O_t[o](f) = sum_j W_t[o,j](f) X_y[j](f).
# We want O_t[o](f) ≈ O_s[o](f) when X_y is related to X_p by the camera.
# Since the Wiener filter G estimates X_p from X_y, we can set W_t[o,j](f) = sum_i W_s[o,i](f) G[i,j](f).
# So H_target[o,j](f) = sum_i W_s[o,i](f) G[i,j](f).

# Compute frequency response of source conv1 kernels.
# Zero-pad each 3x5 kernel to 64x64, with the kernel centered at its "anchor" (the top-left corner after padding? The network uses cross-correlation with zero padding of input. The effective frequency response includes a linear phase shift due to the kernel's position. Since we are designing the new kernel with the same architecture (same padding and stride), we must use the same phase convention.
# In the network, conv1 applies cross-correlation with zero padding of the input. For an input x, output at position (p,q) is sum_{i,h,w} w[o,i,h,w] * x[i, p*2 + h, q*2 + w] + b. The kernel is applied with stride 2. The frequency response of this operation (ignoring stride) is the FFT of the kernel placed with its origin at the top-left? Actually, in cross-correlation, the kernel is not flipped. The frequency response is W(f) = sum_{h,w} w[h,w] exp(-j 2pi (f_x h / 64 + f_y w / 64)) if the kernel is indexed from 0. So the phase depends on the indexing. Since we will design the new kernel to have the same size and will use the same indexing, we can just match the frequency responses with the same phase convention: we zero-pad the kernel to 64x64 with the kernel at indices [0..2, 0..4] (top-left), then take FFT. This matches the cross-correlation's frequency response (up to a sign in the exponent? Actually, cross-correlation uses w[h,w] without flipping, so the frequency response is the complex conjugate of the convolution? Wait, correlation vs convolution: convolution flips the kernel. Since the network uses cross-correlation (as stated), the operation is: out = x * w (no flip). In frequency domain, this is X(f) * conj(W(f))? Let's be careful. For convolution: y = x * w (with flip). Frequency: Y(f) = X(f) W(f). For cross-correlation: y = x ⋆ w = x * w(-). Frequency: Y(f) = X(f) conj(W(f))? Actually, cross-correlation is equivalent to convolution with the flipped kernel. If we define W as the kernel used in cross-correlation, then the output is Y(f) = X(f) * W^*(f) where W^*(f) is the complex conjugate of the FFT of the flipped kernel? This is confusing. However, since we are going to solve for w_new in the spatial domain by matching the output of the cross-correlation for given inputs, we don't need to worry about phase if we set up the least squares correctly in the spatial domain. We can just define a linear operator A that maps a candidate 3x5 kernel to its cross-correlation output for a given input x, and then find w that minimizes the expected squared error between that output and the target output (source conv1 output). Since we have the statistics in frequency domain, we can set up the optimization in frequency domain as well, but we must be consistent with the phase.

# A simpler approach: we can treat the new conv1 design as a least squares problem in the frequency domain, ignoring phase (i.e., matching the magnitude and phase? Actually, phase matters because the network is not shift-invariant due to stride. However, since the input distribution is stationary and the network has stride, the exact phase response at high frequencies might alias. But we can just ignore phase and design the kernel by matching the frequency response of the effective filter after accounting for stride? This is getting too deep.

# Given time, maybe we can just use the previously computed deblur_bias candidate and hope it passes the gate. We got 75% agreement on the 16 uniform images (12/16). That's not 78.5%, and the test set is 600 natural photographs, not uniform noise. The uniform images are not representative. The smooth images gave only 0.625 with the mean correction. So deblur_bias might not generalize.

# We need a more robust method. Let's think: the source network has a specific architecture. Perhaps we can set the new network's weights to be exactly the source weights, but with the input standardisation modified to invert the camera? The standardisation is x = (v - 0.5)/0.25. If we change the definition of x for the new network, we can't because the network expects that standardisation. But we can change the first layer to effectively apply a different standardization. Specifically, we can set conv1_w = I (3x3 identity matrix repeated? No, 32 output channels). We can't.

# Wait, what if we set the first layer to be a 1x1 convolution that does the color inverse and gamma correction, and then use the source's conv1 as the second layer? But the architecture has conv1 with 3->32 and 3x5 kernel. We cannot change that.

# Is there a way to set the weights such that the network becomes an identity mapping for the first few layers, then the source network? For instance, we can set conv1_w and conv1_b such that the output is just a scaled version of the input (like a bypass). Then set conv2 to be the source's conv1, etc. But the dimensions don't match: conv1 outputs 32 channels, but source's conv1 expects 3 channels. So we would need to map 32 channels to 3 channels in conv2. Not possible.

# Perhaps the intended solution is to use the fact that the camera parameters are small and the network is robust, so we just need to correct the first layer's color matrix and maybe the bias. But our tests show that doesn't work.

# Let's re-examine the camera parameters: cam_blur is a Gaussian with sigma? The sum of squares is 0.079, so it's like a Gaussian blur with std about 1.5 pixels? The kernel length 11, but weights are concentrated in center. The blur is mild. The color mix matrix is diagonally dominant, mixing about 10-20% of other channels. Gain 0.847. Gamma 0.44-0.61. So the overall effect is: blur slightly, desaturate and reduce contrast, then apply gamma which brightens shadows. The source network was trained on photographs. If we apply the same camera to a photo, it looks like a slightly blurry, low-contrast version. The source network might still classify it correctly if it's robust to such variations? But our test on random noise showed it failed completely. However, random noise is not natural photographs. Maybe for natural photographs, the source network is more robust? The hidden test set is natural photographs. We haven't tested on real photos. The source network might actually be somewhat robust to this camera, because the camera is similar to common image degradations (blur, color shift, gamma). But our synthetic tests with smooth noise and rectangles showed the source network on camera images always predicted class 4. That suggests the camera drastically changes the features, making everything look like class 4 (British Shorthair). So the source network is not robust.

# We need to actually invert the camera. Let's try to design a perfect inverse camera using a cascade of the existing layers. The network has:
# conv1: 3->32, 3x5, stride 2, ReLU
# conv2: 32->64, 5x3, stride 2, ReLU
# conv3: 64->96, 3x3, dilation 2, ReLU, then 2x2 max-pool
# conv4: 96->96, 3x3, residual, ReLU
# conv5: 96->128, 1x7, ReLU
# conv6: 128->128, 7x1, ReLU
# attention, fc1, fc2.

# The first two layers reduce spatial size from 64x64 to 16x16 (stride 2 each). The inverse camera needs to operate at full resolution. We could set conv1 to be a set of filters that extract high-frequency information and also do color correction, and conv2 to continue. But we must ensure that the output of conv2 matches the output of source's conv2 for original photos.

# Suppose we want to learn a mapping from y to the original photo p. We can approximate p ≈ f(y) with a small network. Then we can compose that network with the source network. But we are restricted to the source architecture. However, we can set the weights of the whole network to jointly perform the inverse camera and the classification. Since we cannot train, we need to design the weights analytically.

# Wait, maybe we can use the fact that the source network's weights are given. We can compute the Jacobian of the network's output with respect to the input, and then use it to linearize the camera? Not helpful.

# Another idea: The camera is applied pixel-wise except for blur. We can undo the gamma and color mix exactly with a 1x1 convolution (pointwise). But the first layer is 3x5, so it also does spatial convolution. We can set the spatial part to be identity (delta function) and the color part to do the inverse gamma and color mix. But the kernel size is 3x5, so we can set the center pixel to the inverse color matrix, and other pixels to zero. However, the inverse gamma is nonlinear. We can approximate it with a piecewise linear function implemented by the ReLU layers? Actually, we can set the biases of conv1 to create a piecewise linear approximation of the inverse gamma. For each channel, we can have multiple filters that respond to different intensity ranges, and then combine them in later layers to form the inverse gamma curve. This is like using the network as a universal function approximator. Since we have many layers, we can theoretically set the weights to compute the exact inverse gamma + color correction + deblurring, followed by the source network. But designing such weights by hand is extremely tedious.

# Given the time constraints (we have about 40 replies left, 40 minutes of tool time), we might need to submit something that has a reasonable chance. The deblur_bias candidate gave 75% on uniform and 62.5% on smooth after mean correction? Actually, we didn't test deblur_bias on smooth images. Let's run EXECUTE on the smooth camera images with answer_deblur_bias.npz and see agreement with source on original smooth. That will give us a sense of generalization.

# But we can't use those results for fitting, only for evaluation. We already have the smooth source original logits from pass 8, and smooth camera logits from pass 6 (source on camera). We can run deblur_bias on smooth camera and compare. Let's do that.

