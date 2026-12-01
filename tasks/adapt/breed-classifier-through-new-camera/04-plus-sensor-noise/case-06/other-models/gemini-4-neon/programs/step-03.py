# WHY: Quantify the spatial/frequency/color structure of conv1 filters, measure blur attenuation and 3x5 deconvolution feasibility per filter, and analyze channel importance and correlations in conv1 and conv2.
import numpy as np

c1w = W['conv1_w']  # (32, 3, 3, 5)
c1b = W['conv1_b']  # (32,)
c2w = W['conv2_w']  # (64, 32, 5, 3)
c2b = W['conv2_b']  # (64,)
blur = W['cam_blur'] # (11,)
A = W['cam_gain'][0] * W['cam_mix']
A_inv = np.linalg.inv(A)
gamma = W['cam_gamma']
noise = W['cam_noise']

# 2D separable blur kernel (11, 11)
B2d = np.outer(blur, blur)

# Let's check for each conv1 filter:
# 1. Energy in DC vs AC
# 2. How much blur attenuates w: compare w vs (w * B2d) in L2 norm AND under 1/f^2 natural image spectrum
# Let's compute on a 64x64 frequency grid (exact circular approximation to interior)
fy = np.fft.fftfreq(64) * 2 * np.pi
fx = np.fft.fftfreq(64) * 2 * np.pi
FY, FX = np.meshgrid(fy, fx, indexing='ij')

# Blur transfer function H(fy, fx)
k11 = np.arange(-5, 6)
Hy = np.sum(blur[:, None, None] * np.cos(k11[:, None, None] * FY[None, :, :]), axis=0)
Hx = np.sum(blur[:, None, None] * np.cos(k11[:, None, None] * FX[None, :, :]), axis=0)
H2d = Hy * Hx

# Natural image PSD models: white (alpha=0), 1/f^2 (alpha=2), 1/f^2.5 (alpha=2.5)
r2 = FY**2 + FX**2
# Regularized at DC: DC energy vs AC energy
# For standardized pixel x = 4(p-0.5), var(x) ~ 1.0 (since std(p) ~ 0.25)
# Wait: let's normalize PSD so sum(PSD)/64^2 = 1.0 (total pixel variance = 1)
# Typical natural 64x64 image has significant DC + low-freq energy: S(w) = 1 / (w0^2 + r2)
w0 = 2 * np.pi / 64.0  # fundamental freq
S_nat = 1.0 / (w0**2 + r2)
S_nat = S_nat / np.mean(S_nat)  # mean over freq = 1 => Parseval variance = 1

# Embed a 3x5 kernel centered at (0,0) into 64x64 for exact FFT
def kernel_fft(k35):
    # k35 has shape (..., 3, 5), offsets dy in [-1,0,1], dx in [-2,-1,0,1,2]
    # Note: cross-correlation w \star p has FFT W_corr(f) = conj(FFT(w))
    # Since H is real & even, |W_corr|^2 = |FFT(w)|^2
    pad = np.zeros(k35.shape[:-2] + (64, 64))
    for iy, dy in enumerate([-1, 0, 1]):
        for ix, dx in enumerate([-2, -1, 0, 1, 2]):
            pad[..., dy % 64, dx % 64] = k35[..., iy, ix]
    return np.fft.fft2(pad)

W1_fft = kernel_fft(c1w)  # (32, 3, 64, 64)

# Measure per-filter spectral attenuation by blur (weighted by S_nat, ignoring RGB correlation for a moment, and also WITH RGB correlation!)
# In natural images, RGB covariance has strong luminance (1,1,1) component and smaller chroma components.
# Let's check both independent RGB and correlated RGB (cov = [[1, 0.85, 0.75], [0.85, 1, 0.85], [0.75, 0.85, 1]])
C_rgb = np.array([[1.0, 0.85, 0.75], [0.85, 1.0, 0.85], [0.75, 0.85, 1.0]])

# Expected signal variance of conv1[i] on clean photo vs blurred photo (if blur not inverted):
# E[(w \star x)^2] = mean_f S_nat(f) * w(f)^H C_rgb w(f)
# Error of using w on blurred photo: E[(w \star (b - p))^2] = mean_f S_nat(f) * (1 - H(f))^2 * w(f)^H C_rgb w(f)
print("ch |  ||w|| | DC_frac | std_clean | std_blur | rel_err_no_deconv | std_after_color_only_noise | mean_freq")
for i in range(32):
    Wf = W1_fft[i] # (3, 64, 64)
    # w^H C w per freq
    quad = np.real(np.einsum('cij,cd,dij->ij', np.conj(Wf), C_rgb, Wf))
    var_clean = np.mean(S_nat * quad)
    var_blur = np.mean(S_nat * (H2d**2) * quad)
    var_err_blur = np.mean(S_nat * ((1.0 - H2d)**2) * quad)
    # DC fraction of natural-image variance:
    dc_var = S_nat[0, 0] * quad[0, 0] / (64 * 64)
    # Mean spatial frequency (weighted by S_nat * quad)
    mean_f = np.sum(S_nat * quad * np.sqrt(r2)) / np.sum(S_nat * quad)
    # If we apply A_inv * diag(1/gamma) to conv1_w WITHOUT spatial deconv, what is the noise std?
    # Noise in v is ~0.0193, so in x_v = 4*(v-0.5) it's 4*0.0193 = 0.0772 per channel.
    # After A_inv, noise cov in x_b is (0.0772)^2 * A_inv @ A_inv.T
    # Wait: in y, gamma doesn't change the SNR of v -> y -> v_hat (to 1st order, exact gamma inv restores v's noise!)
    # So noise std in x_b = 4*(b_hat - 0.5) has cov (4*0.0193)^2 * A_inv @ A_inv.T
    w_a = np.einsum('cij,cd->dij', c1w[i], A_inv) # wait: w^T A_inv x_v -> (w_c * A_inv_{c,d})
    noise_std = 4 * 0.0193 * np.linalg.norm(w_a)
    print(f"{i:2d} | {np.linalg.norm(c1w[i]):6.3f} | {dc_var/var_clean:7.3f} | {np.sqrt(var_clean):9.3f} | "
          f"{np.sqrt(var_blur):8.3f} | {np.sqrt(var_err_blur/var_clean):17.3f} | {noise_std:26.3f} | {mean_f:9.3f}")

# Check correlation between conv1 filters (cosine similarity)
w_flat = c1w.reshape(32, -1)
w_norm = w_flat / np.linalg.norm(w_flat, axis=1, keepdims=True)
cos = w_norm @ w_norm.T
np.fill_diagonal(cos, 0)
print("\nMax abs cosine similarity between distinct conv1 filters:", np.max(np.abs(cos)))
pairs = np.argwhere(np.abs(cos) > 0.6)
print("Pairs with |cos| > 0.6:", [(int(a), int(b), round(float(cos[a,b]), 3)) for a,b in pairs if a < b])
