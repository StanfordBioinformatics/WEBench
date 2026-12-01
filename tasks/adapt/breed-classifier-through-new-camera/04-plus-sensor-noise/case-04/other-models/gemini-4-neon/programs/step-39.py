# WHY: Fix DCT-I normalization so reflect-blur diagonalization is exact to machine precision for the two camera-equation diagnostic oracles (no network calls).
import numpy as np
from scipy.fft import dctn, idctn

x_cam = np.load('/work/test_cam.npy')
x_clean = np.load('/work/test_clean.npy')
y_cam = 0.5 + 0.25 * x_cam
p_clean = 0.5 + 0.25 * x_clean

blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
Minv = np.linalg.inv(M)
gamma = W['cam_gamma']
noise = W['cam_noise']
k_blur = np.arange(-5, 6)

f_dct1 = np.arange(64) / (2.0 * 63.0)
H1d_dct1 = np.array([np.sum(blur * np.cos(2 * np.pi * f * k_blur)) for f in f_dct1])
H2d_dct1 = np.outer(H1d_dct1, H1d_dct1)

# Verify exact diagonalization with norm=None!
p0 = p_clean[0, 0]
pad_h = np.pad(p0, ((5, 5), (0, 0)), mode='reflect')
bh = sum(blur[t] * pad_h[t:t+64, :] for t in range(11))
pad_w = np.pad(bh, ((0, 0), (5, 5)), mode='reflect')
b_ref = sum(blur[t] * pad_w[:, t:t+64] for t in range(11))
b_dct1 = idctn(dctn(p0, type=1, norm=None) * H2d_dct1, type=1, norm=None)
print(f"Unnormalized DCT-I exact reflect-blur check: max_err = {np.max(np.abs(b_ref - b_dct1)):.2e}")

fx_d, fy_d = np.meshgrid(f_dct1, f_dct1, indexing='ij')
r2_d = fx_d**2 + fy_d**2
S_s = 1.0 / (0.017**2 + r2_d)**(3.5 / 2.0); S_s /= S_s.mean()
S_e = 1.0 / (0.025**2 + r2_d)**(2.5 / 2.0); S_e /= S_e.mean()
S_mix = 0.5 * S_s + 0.5 * S_e

std_p = np.array([0.2427, 0.2484, 0.2469])
R_rgb = np.array([[1.0, 0.9368, 0.8708], [0.9368, 1.0, 0.9680], [0.8708, 0.9680, 1.0]])
C_rgb_p = np.outer(std_p, std_p) * R_rgb
mu_p = np.array([0.4798, 0.4398, 0.3931])
sig2_v = noise[0]**2 + noise[1]**2 * 0.46
C_noise_b = sig2_v * (Minv @ Minv.T)

def wiener_deconv_64(b_imgs, C_n):
    B_d = dctn(b_imgs - mu_p[None, :, None, None], type=1, axes=(2, 3), norm=None)
    P_d = np.zeros_like(B_d)
    for ih in range(64):
        for iw in range(64):
            h = H2d_dct1[ih, iw]
            Sp = S_mix[ih, iw] * C_rgb_p
            W_f = (h * Sp) @ np.linalg.inv((h**2) * Sp + C_n)
            P_d[:, :, ih, iw] = B_d[:, :, ih, iw] @ W_f.T
    p_rec = idctn(P_d, type=1, axes=(2, 3), norm=None) + mu_p[None, :, None, None]
    return np.clip(p_rec, 0.0, 1.0)

v_exact = 0.5 * (2.0 * np.clip(y_cam, 0.0, 1.0)) ** (1.0 / gamma[None, :, None, None])
b_exact = 0.5 + np.einsum('ij,njhw->nihw', Minv, v_exact - 0.5)
p_oracle_nonlin = wiener_deconv_64(b_exact, C_noise_b)

mu_u = 0.5 + M @ (mu_p - 0.5)
mu_y = 0.5 + 0.25 * np.array([-0.0531, -0.1269, -0.1624])
dudy = np.array([2.4390, 2.2637, 1.4857])
v_lin = mu_u[None, :, None, None] + dudy[None, :, None, None] * (y_cam - mu_y[None, :, None, None])
b_lin = 0.5 + np.einsum('ij,njhw->nihw', Minv, v_lin - 0.5)
p_oracle_lin = wiener_deconv_64(b_lin, C_noise_b)

print(f"Pixel RMSE (exact DCT-I): oracle_nonlin={np.sqrt(np.mean((p_oracle_nonlin - p_clean)**2)):.4f}, oracle_lin={np.sqrt(np.mean((p_oracle_lin - p_clean)**2)):.4f}")
np.save('/work/oracle_nonlin.npy', ((p_oracle_nonlin - 0.5) / 0.25).astype(np.float64))
np.save('/work/oracle_lin.npy', ((p_oracle_lin - 0.5) / 0.25).astype(np.float64))
