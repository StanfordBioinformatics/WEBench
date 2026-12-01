# WHY: Jointly infer the training dataset's natural-image prior (L, rho_c, sigma_p) from conv1_w, conv2_b, conv2_w, and conv3_b folded-BN structure, audit the exact sign/magnitude of db2, db3, and border zero-padding bias, and check how prior choice and ridge affect W2_480 and b2_480.
import numpy as np
from scipy.stats import norm
from numpy.polynomial.hermite_e import hermegauss, hermeval

c1w, c1b = W['conv1_w'], W['conv1_b']
c2w, c2b = W['conv2_w'], W['conv2_b']
c3w, c3b = W['conv3_w'], W['conv3_b']
blur = W['cam_blur']
A = W['cam_gain'][0] * W['cam_mix']
A_inv = np.linalg.inv(A)
gamma = W['cam_gamma']
noise = W['cam_noise']

w_dc = c1w.sum(axis=(2, 3))
mu_x, _, _, _ = np.linalg.lstsq(-w_dc, c1b, rcond=None)
mu_p = 0.5 + 0.25 * mu_x
beta1_bn = c1b + w_dc @ mu_x
W_src = c1w.reshape(32, 45).T
W2_src = c2w.reshape(64, 480)
c2_dc = c2w.sum(axis=(2, 3))
c3_dc = c3w.sum(axis=(2, 3))

def relu_hermite_coeffs(beta, K=24):
    beta = np.asarray(beta, dtype=np.float64)
    out = np.zeros((K + 1,) + beta.shape)
    phi = norm.pdf(beta); Phi = norm.cdf(beta)
    out[0] = phi + beta * Phi; out[1] = Phi
    He_prev2 = np.ones_like(beta); He_prev1 = beta.copy()
    sqrt_fact = 1.0
    for k in range(2, K + 1):
        sqrt_fact *= np.sqrt(k)
        if k == 2: He_cur = He_prev2
        elif k == 3: He_cur = He_prev1
        else:
            He_cur = beta * He_prev1 - (k - 3) * He_prev2
            He_prev2, He_prev1 = He_prev1, He_cur
        out[k] = ((-1.0) ** k) * phi * He_cur / sqrt_fact
    return out

N = 128
y = np.fft.fftfreq(N) * N; x = np.fft.fftfreq(N) * N
Y, X = np.meshgrid(y, x, indexing='ij')
dist = np.sqrt(Y**2 + X**2)
coords = [(c, dy, dx) for c in range(3) for dy in [-1, 0, 1] for dx in [-2, -1, 0, 1, 2]]
c_arr = np.array([c for c, _, _ in coords])
y_arr = np.array([dy for _, dy, _ in coords])
x_arr = np.array([dx for _, _, dx in coords])
grid_pos = [(ky, kx) for ky in [-2, -1, 0, 1, 2] for kx in [-1, 0, 1]]

print("=== 1. JOINT WEIGHT-ONLY BN LOCK ON (L, p_exp, rho_c, sigma_p) ACROSS conv1, conv2, conv3 ===")
# Note: in conv2, the input is a 32x32 map with zero-padding (2,1). On average across the 16x16 output positions,
# the fraction of non-padded taps is:
# Height (5 taps, pad 2, stride 2, 16 out rows at centers 0,2,...,30):
#   row 0: taps -2,-1 padded (3/5 valid); row 15 (center 30): tap +2 at 32 padded (4/5 valid); rows 1..14: 5/5 valid
#   avg valid fraction in H = (3 + 4 + 14*5) / (16*5) = 77/80 = 0.9625!
# Width (3 taps, pad 1, stride 2, 16 out cols at centers 0,2,...,30):
#   col 0: tap -1 padded (2/3 valid); cols 1..15: 3/3 valid
#   avg valid fraction in W = (2 + 15*3) / (16*3) = 47/48 = 0.9792!
# Combined avg valid tap fraction in conv2 = (77/80)*(47/48) = 0.9424!
# WHOA! CHECK THAT! Because BN during training averages over ALL 16x16 spatial locations (including the padded borders!),
# the EXACT spatial-average effective weight sum of conv2 is NOT 1.000 * sum(conv2_w), it is ~0.942 * sum(conv2_w) (more precisely, weighted per tap (ky, kx))!!
valid_h = np.array([15/16, 15/16, 16/16, 16/16, 15/16]) # wait: let's compute exact valid fraction for each (ky, kx)!
valid_w2 = np.zeros((5, 3))
for iy, ky in enumerate([-2, -1, 0, 1, 2]):
    cnt_h = sum(1 for oh in range(16) if 0 <= 2*oh + ky < 32)
    for ix, kx in enumerate([-1, 0, 1]):
        cnt_w = sum(1 for ow in range(16) if 0 <= 2*ow + kx < 32)
        valid_w2[iy, ix] = (cnt_h / 16.0) * (cnt_w / 16.0)
print("Exact conv2 spatial valid-tap fraction per (ky, kx):\n", np.round(valid_w2, 4))
print("Mean valid-tap fraction in conv2:", valid_w2.mean())

# Same for conv3 (3x3, dilation 2, padding 2, stride 1 on 16x16)!
valid_w3 = np.zeros((3, 3))
for iy, ky in enumerate([-2, 0, 2]):
    cnt_h = sum(1 for oh in range(16) if 0 <= oh + ky < 16)
    for ix, kx in enumerate([-2, 0, 2]):
        cnt_w = sum(1 for ow in range(16) if 0 <= ow + kx < 16)
        valid_w3[iy, ix] = (cnt_h / 16.0) * (cnt_w / 16.0)
print("Exact conv3 spatial valid-tap fraction per (ky, kx):\n", np.round(valid_w3, 4))
print("Mean valid-tap fraction in conv3:", valid_w3.mean())

# Effective BN DC sums accounting for exact zero-padding!
c2_dc_eff = np.einsum('jiyx,yx->ji', c2w, valid_w2)
c3_dc_eff = np.einsum('jiyx,yx->ji', c3w, valid_w3)

# Now test (L, rho_c, sigma_p) against conv1 std CV, conv2_b slope & resid, conv2 std CV, conv3_b slope & resid!
for L in [10.0, 14.0, 18.0, 22.0]:
    R_s = np.exp(-dist / L)
    for rho_c in [0.90, 0.93]:
        for sp in [0.22, 0.24, 0.26]:
            C_rgb = (4 * sp)**2 * np.array([[1.0, rho_c, rho_c**1.8], [rho_c, 1.0, rho_c], [rho_c**1.8, rho_c, 1.0]])
            # Source 480x480 pre-act covariance Z_ss
            Z_ss = np.zeros((32, 15, 32, 15))
            Wss_d = {}
            for dy_g in range(-4, 5):
                for dx_g in range(-2, 3):
                    dy = (y_arr[:, None] - y_arr[None, :] - 2*dy_g) % N
                    dx = (x_arr[:, None] - x_arr[None, :] - 2*dx_g) % N
                    Rpp = C_rgb[c_arr[:, None], c_arr[None, :]] * R_s[dy, dx]
                    Wss_d[(dy_g, dx_g)] = W_src.T @ Rpp @ W_src
            for p1, (ky1, kx1) in enumerate(grid_pos):
                for p2, (ky2, kx2) in enumerate(grid_pos):
                    Z_ss[:, p1, :, p2] = Wss_d[(ky2-ky1, kx2-kx1)]
            Z_ss = Z_ss.reshape(480, 480)
            s1_480 = np.sqrt(np.diag(Z_ss))
            s1 = s1_480[::15]
            R_480 = Z_ss / np.outer(s1_480, s1_480); np.fill_diagonal(R_480, 1.0)
            beta_480 = np.repeat(beta1_bn, 15) / s1_480
            Ck = relu_hermite_coeffs(beta_480, K=20)
            mu_a1_480 = s1_480 * Ck[0]
            mu_a1 = mu_a1_480[::15]
            S_ss = np.zeros((480, 480))
            Rk = R_480.copy()
            for k in range(1, 21):
                sck = s1_480 * Ck[k]
                S_ss += np.outer(sck, sck) * Rk
                if k < 20: Rk = Rk * R_480
            ex_v = (s1_480**2) * ((1 + beta_480**2)*norm.cdf(beta_480) + beta_480*norm.pdf(beta_480) - Ck[0]**2)
            ap_v = (s1_480**2) * np.sum(Ck[1:]**2, axis=0)
            S_ss[np.diag_indices(480)] += np.maximum(0.0, ex_v - ap_v)

            # Check conv2_b fit (using exact border-averaged c2_dc_eff!)
            pred_b2 = -(c2_dc_eff @ mu_a1)
            sl2 = np.cov(c2b, pred_b2)[0, 1] / np.var(pred_b2)
            res2 = c2b - pred_b2

            # Check conv2 std and conv3_b fit!
            s2 = np.sqrt(np.maximum(1e-10, np.sum((W2_src @ S_ss) * W2_src, axis=1)))
            m2 = c2b + c2_dc_eff @ mu_a1
            mu_a2 = s2 * norm.pdf(m2 / s2) + m2 * norm.cdf(m2 / s2)
            pred_b3 = -(c3_dc_eff @ mu_a2)
            sl3 = np.cov(c3b, pred_b3)[0, 1] / np.var(pred_b3)
            res3 = c3b - pred_b3

            if rho_c == 0.93:
                print(f"L={L:4.1f}, sp={sp:.2f}: c1_std={s1.mean():.3f}(CV={s1.std()/s1.mean():.3f}) | "
                      f"b2_sl={sl2:.3f}, res2_std={res2.std():.3f} | "
                      f"c2_std={s2.mean():.3f}(CV={s2.std()/s2.mean():.3f}) | "
                      f"b3_sl={sl3:.3f}, res3_std={res3.std():.3f}")
