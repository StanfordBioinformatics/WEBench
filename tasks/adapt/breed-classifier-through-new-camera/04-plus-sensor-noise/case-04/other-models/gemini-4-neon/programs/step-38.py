# WHY: Compute pure camera-equation image-space reconstructions (exact nonlinear gamma + 64x64 Wiener vs linear gamma + 64x64 Wiener) to diagnose the exact physical error ceiling via EXECUTE (no network calls in Python).
import numpy as np

x_cam = np.load('/work/test_cam.npy')      # (16, 3, 64, 64)
x_clean = np.load('/work/test_clean.npy')  # (16, 3, 64, 64)
y_cam = 0.5 + 0.25 * x_cam                 # in [0, 1]
p_clean = 0.5 + 0.25 * x_clean

blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
Minv = np.linalg.inv(M)
gamma = W['cam_gamma']
noise = W['cam_noise']

# 2D blur MTF on 64x64
freqs = np.fft.fftfreq(64)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2_f = fx**2 + fy**2
k_blur = np.arange(-5, 6)
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k_blur)) for f in freqs])
H2d = np.outer(H1d, H1d)

# 1. Exact nonlinear gamma inverse + exact M^{-1}:
# y_c = 0.5 * (2*v_c)^gamma_c => v_c = 0.5 * (2*y_c)^(1/gamma_c)
v_exact = 0.5 * (2.0 * np.clip(y_cam, 0.0, 1.0)) ** (1.0 / gamma[None, :, None, None])
b_exact = 0.5 + np.einsum('ij,njhw->nihw', Minv, v_exact - 0.5)

# Sensor noise variance in b_exact:
# Var(v_c) ≈ noise[0]^2 + noise[1]^2 * 0.46 ≈ 0.000406 per channel
sig2_v = noise[0]**2 + noise[1]**2 * 0.46
# Noise covariance in b = M^{-1} v is sig2_v * M^{-1} M^{-T}
C_noise_b = sig2_v * (Minv @ Minv.T)

# 64x64 2D Multi-channel Wiener deconvolution of b_exact -> p_hat using our inferred 2-regime PSD (smooth+edge)!
# Use DCT-II (reflect boundary!) to match reflect blur exactly!
from scipy.fft import dctn, idctn
# For symmetric 11-tap blur with reflect padding (numpy 'reflect' = whole-sample symmetric, i.e., DCT-I!),
# let's check DCT-II/FFT accuracy on p_clean vs b_exact!
# In 2D FFT (or DCT-I), H2d(f) is exact! Let's use DCT-I (type=1) which EXACTLY diagonalizes numpy 'reflect' padding!!
# Wait: verify that DCT-I diagonalizes numpy 'reflect' blur!
p0 = p_clean[0, 0]
pad_h = np.pad(p0, ((5, 5), (0, 0)), mode='reflect')
bh = sum(blur[t] * pad_h[t:t+64, :] for t in range(11))
pad_w = np.pad(bh, ((0, 0), (5, 5)), mode='reflect')
b_ref = sum(blur[t] * pad_w[:, t:t+64] for t in range(11))

# DCT-I eigenvalues for symmetric kernel on length N=64: f_k = k / (2*(N-1)) for k = 0..N-1!
f_dct1 = np.arange(64) / (2.0 * 63.0)
H1d_dct1 = np.array([np.sum(blur * np.cos(2 * np.pi * f * k_blur)) for f in f_dct1])
H2d_dct1 = np.outer(H1d_dct1, H1d_dct1)
b_dct1 = idctn(dctn(p0, type=1, norm='ortho') * H2d_dct1, type=1, norm='ortho')
print(f"DCT-I exact diagonalization check of reflect blur: max_err = {np.max(np.abs(b_ref - b_dct1)):.2e}")

# Build 2-regime natural-image PSD in DCT-I frequency coordinates
fx_d, fy_d = np.meshgrid(f_dct1, f_dct1, indexing='ij')
r2_d = fx_d**2 + fy_d**2
S_s = 1.0 / (0.017**2 + r2_d)**(3.5 / 2.0); S_s /= S_s.mean()
S_e = 1.0 / (0.025**2 + r2_d)**(2.5 / 2.0); S_e /= S_e.mean()
S_mix = 0.5 * S_s + 0.5 * S_e

# Weight-inferred color covariance C_rgb_p (std ~ 0.246, R_rgb ~ [0.937, 0.968, 0.871])
std_p = np.array([0.2427, 0.2484, 0.2469])
R_rgb = np.array([[1.0, 0.9368, 0.8708], [0.9368, 1.0, 0.9680], [0.8708, 0.9680, 1.0]])
C_rgb_p = np.outer(std_p, std_p) * R_rgb
mu_p = np.array([0.4798, 0.4398, 0.3931])

# Exact 3x3 frequency-by-frequency multi-channel Wiener filter in DCT-I domain:
# b_hat(f) = H(f) p(f) + n_b(f) => W(f) = H(f) S(f) C_rgb_p (H(f)^2 S(f) C_rgb_p + C_noise_b)^{-1}
def wiener_deconv_64(b_imgs, C_n):
    # b_imgs: (16, 3, 64, 64)
    B_d = dctn(b_imgs - mu_p[None, :, None, None], type=1, axes=(2, 3), norm='ortho')
    P_d = np.zeros_like(B_d)
    for ih in range(64):
        for iw in range(64):
            h = H2d_dct1[ih, iw]
            Sp = S_mix[ih, iw] * C_rgb_p
            W_f = (h * Sp) @ np.linalg.inv((h**2) * Sp + C_n)
            P_d[:, :, ih, iw] = B_d[:, :, ih, iw] @ W_f.T
    p_rec = idctn(P_d, type=1, axes=(2, 3), norm='ortho') + mu_p[None, :, None, None]
    return np.clip(p_rec, 0.0, 1.0)

p_oracle_nonlin = wiener_deconv_64(b_exact, C_noise_b)

# 2. Best affine-linearized gamma inverse + exact M^{-1} + SAME 64x64 Wiener deconv!
# Use exact 1D Beta affine inverse from earlier: du/dy = [2.439, 2.264, 1.486], mu_xy = [-0.0531, -0.1269, -0.1624], mu_u = 0.5 + M(mu_p - 0.5)
mu_u = 0.5 + M @ (mu_p - 0.5)
mu_y = 0.5 + 0.25 * np.array([-0.0531, -0.1269, -0.1624])
dudy = np.array([2.4390, 2.2637, 1.4857])
v_lin = mu_u[None, :, None, None] + dudy[None, :, None, None] * (y_cam - mu_y[None, :, None, None])
b_lin = 0.5 + np.einsum('ij,njhw->nihw', Minv, v_lin - 0.5)
p_oracle_lin = wiener_deconv_64(b_lin, C_noise_b)

# Print pixel-space RMSE of both oracles vs p_clean!
print(f"Pixel RMSE (in [0,1]):")
print(f"  Raw y_cam vs p_clean:         {np.sqrt(np.mean((y_cam - p_clean)**2)):.4f}")
print(f"  b_exact (no deconv) vs clean: {np.sqrt(np.mean((b_exact - p_clean)**2)):.4f}")
print(f"  oracle_nonlin (64x64 Wiener): {np.sqrt(np.mean((p_oracle_nonlin - p_clean)**2)):.4f}")
print(f"  oracle_lin    (64x64 Wiener): {np.sqrt(np.mean((p_oracle_lin - p_clean)**2)):.4f}")

np.save('/work/oracle_nonlin.npy', ((p_oracle_nonlin - 0.5) / 0.25).astype(np.float64))
np.save('/work/oracle_lin.npy', ((p_oracle_lin - 0.5) / 0.25).astype(np.float64))
print("Saved /work/oracle_nonlin.npy and /work/oracle_lin.npy")
