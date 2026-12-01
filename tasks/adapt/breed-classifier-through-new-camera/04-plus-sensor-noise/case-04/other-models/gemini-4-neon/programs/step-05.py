# WHY: Run exact Mehler error budget for the nonlinear camera across natural-image PSD models (weights and camera equations only).
import math
import numpy as np
from numpy.polynomial.hermite_e import hermegauss

w1 = W['conv1_w']  # (32, 3, 3, 5)
b1 = W['conv1_b']  # (32,)
blur = W['cam_blur']
M = W['cam_gain'][0] * W['cam_mix']
gamma = W['cam_gamma']
noise = W['cam_noise']
W1m = w1.reshape(32, 45)

N_grid = 64
freqs = np.fft.fftfreq(N_grid)
fx, fy = np.meshgrid(freqs, freqs, indexing='ij')
r2 = fx**2 + fy**2
k = np.arange(-5, 6)
H1d = np.array([np.sum(blur * np.cos(2 * np.pi * f * k)) for f in freqs])
H2d = np.outer(H1d, H1d)

zu, wu = hermegauss(35)
wu = wu / np.sqrt(2 * np.pi)
ze, we = hermegauss(15)
we = we / np.sqrt(2 * np.pi)

N_herm = 12
He = np.zeros((N_herm + 1, len(zu)))
He[0] = 1.0
He[1] = zu
for n in range(2, N_herm + 1):
    He[n] = zu * He[n-1] - (n - 1) * He[n-2]
fact = np.array([math.factorial(n) for n in range(N_herm + 1)], dtype=float)
psi = He / np.sqrt(fact)[:, None]

coords = [(c, h, w) for c in range(3) for h in range(-1, 2) for w in range(-2, 3)]
D = len(coords)
coords7 = [(c, h, w) for c in range(3) for h in range(-3, 4) for w in range(-3, 4)]
D7 = len(coords7)
idx_center = [coords.index((c, 0, 0)) for c in range(3)]

def run_budget(beta, f0, std_p=0.24, rho_rgb=0.85):
    S_p = 1.0 / (f0**2 + r2)**(beta / 2.0)
    S_p /= S_p.mean()
    R_p = np.fft.ifft2(S_p).real
    R_b = np.fft.ifft2(S_p * H2d**2).real
    R_pb = np.fft.ifft2(S_p * H2d).real
    print(f"\n================ PSD beta={beta}, f0={f0:.4f}, std_p={std_p}, rho_rgb={rho_rgb} ================")
    print(f"R_p(0,1)={R_p[0,1]:.4f}, R_p(0,2)={R_p[0,2]:.4f}, R_p(0,4)={R_p[0,4]:.4f} | R_b(0,0)={R_b[0,0]:.4f}")

    C_rgb_p = (std_p**2) * ((1 - rho_rgb) * np.eye(3) + rho_rgb * np.ones((3, 3)))
    C_rgb_u0 = M @ C_rgb_p @ M.T * R_b[0, 0]
    sig_u = np.sqrt(np.diag(C_rgb_u0))
    print("std of u (R,G,B):", np.round(sig_u, 4))

    mu_xy = np.zeros(3)
    coeff = np.zeros((3, N_herm + 1))
    noise_var_xy = np.zeros(3)
    total_var_xy = np.zeros(3)
    for c in range(3):
        u_pts = np.clip(0.5 + sig_u[c] * zu, 0.0, 1.0)
        sig_e = np.sqrt(noise[0]**2 + noise[1]**2 * u_pts)
        v_grid = np.clip(u_pts[:, None] + sig_e[:, None] * ze[None, :], 0.0, 1.0)
        y_grid = 0.5 * (2.0 * v_grid) ** gamma[c]
        xy_grid = (y_grid - 0.5) / 0.25
        bar_phi = xy_grid @ we
        bar_phi2 = (xy_grid**2) @ we
        cond_var = bar_phi2 - bar_phi**2
        mu_xy[c] = wu @ bar_phi
        noise_var_xy[c] = wu @ cond_var
        total_var_xy[c] = (wu @ bar_phi2) - mu_xy[c]**2
        for n in range(N_herm + 1):
            coeff[c, n] = wu @ (bar_phi * psi[n])

    for c, nm in enumerate(['R', 'G', 'B']):
        lin_v = coeff[c, 1]**2
        nl_v = np.sum(coeff[c, 2:]**2)
        print(f"  {nm}: mean(xy)={mu_xy[c]:+.4f} | lin={100*lin_v/total_var_xy[c]:.2f}% nonlin={100*nl_v/total_var_xy[c]:.2f}% noise={100*noise_var_xy[c]/total_var_xy[c]:.2f}%")

    C_rgb_xp = C_rgb_p / (0.25**2)
    C_xp_u0 = (C_rgb_p / 0.25) @ M.T
    C_rgb_u_spatial = M @ C_rgb_p @ M.T

    Sigma_pp = np.zeros((D, D))
    Sigma_py = np.zeros((D, D))
    Sigma_yy = np.zeros((D, D))
    Sigma_yy_lin = np.zeros((D, D))
    Sigma_yy_nn = np.zeros((D, D))

    for i, (c1, h1, w1_) in enumerate(coords):
        for j, (c2, h2, w2_) in enumerate(coords):
            dh = (h1 - h2) % N_grid
            dw = (w1_ - w2_) % N_grid
            Sigma_pp[i, j] = C_rgb_xp[c1, c2] * R_p[dh, dw]
            Sigma_py[i, j] = coeff[c2, 1] * (C_xp_u0[c1, c2] * R_pb[dh, dw]) / sig_u[c2]
            rho_u = np.clip((C_rgb_u_spatial[c1, c2] * R_b[dh, dw]) / (sig_u[c1] * sig_u[c2]), -1.0, 1.0)
            s_lin = coeff[c1, 1] * coeff[c2, 1] * rho_u
            s_nl = sum(coeff[c1, n] * coeff[c2, n] * (rho_u**n) for n in range(2, N_herm + 1))
            nt = noise_var_xy[c1] if (i == j) else 0.0
            Sigma_yy[i, j] = s_lin + s_nl + nt
            Sigma_yy_lin[i, j] = s_lin + nt
            Sigma_yy_nn[i, j] = s_lin + s_nl

    tot_sig_var = np.sum((W1m @ Sigma_pp) * W1m)
    noise_diag = np.array([noise_var_xy[c] for (c, _, _) in coords])

    def eval_W(W_cand, label):
        mse = np.sum((W_cand @ Sigma_yy) * W_cand) - 2 * np.sum((W_cand @ Sigma_py.T) * W1m) + tot_sig_var
        var_true = np.sum((W1m @ Sigma_pp) * W1m, axis=1)
        var_hat = np.sum((W_cand @ Sigma_yy) * W_cand, axis=1)
        cov_th = np.sum((W_cand @ Sigma_py.T) * W1m, axis=1)
        corr = cov_th / np.sqrt(var_true * var_hat + 1e-12)
        nvar = np.sum((W_cand**2) * noise_diag[None, :])
        print(f"  {label:38s}: rel_MSE={mse/tot_sig_var:.4f} (R^2={1-mse/tot_sig_var:.4f}) | mean_corr={corr.mean():.4f} (min={corr.min():.4f}) | std_rat={np.sqrt(var_hat/var_true).mean():.3f} | noise={nvar/tot_sig_var:.4f}")

    eval_W(W1m, "0. Unadapted source conv1")
    A_tan = np.linalg.inv(M) @ np.diag(1.0 / gamma)
    W_tan = np.einsum('oiHW,ij->ojHW', w1, A_tan).reshape(32, 45)
    eval_W(W_tan, "1. Color + 1/gamma, no deconv")
    A_buss = Sigma_py[np.ix_(idx_center, idx_center)] @ np.linalg.inv(Sigma_yy[np.ix_(idx_center, idx_center)])
    W_buss = np.einsum('oiHW,ij->ojHW', w1, A_buss).reshape(32, 45)
    eval_W(W_buss, "2. Optimal 1x1 color+gamma, no deconv")
    W_wiener = W1m @ Sigma_py @ np.linalg.inv(Sigma_yy)
    eval_W(W_wiener, "3. Optimal 3x5 Wiener conv1 (FULL)")

    W_wl = W1m @ Sigma_py @ np.linalg.inv(Sigma_yy_lin)
    mse_l = np.sum((W_wl @ Sigma_yy_lin) * W_wl) - 2 * np.sum((W_wl @ Sigma_py.T) * W1m) + tot_sig_var
    W_wn = W1m @ Sigma_py @ np.linalg.inv(Sigma_yy_nn)
    mse_n = np.sum((W_wn @ Sigma_yy_nn) * W_wn) - 2 * np.sum((W_wn @ Sigma_py.T) * W1m) + tot_sig_var
    print(f"  [Ablation] Linear gamma (blur+noise):   rel_MSE={mse_l/tot_sig_var:.4f} (R^2={1-mse_l/tot_sig_var:.4f})")
    print(f"  [Ablation] Zero noise (blur+gamma):     rel_MSE={mse_n/tot_sig_var:.4f} (R^2={1-mse_n/tot_sig_var:.4f})")

    # 7x7 ablation
    S_py7 = np.zeros((D, D7))
    S_yy7 = np.zeros((D7, D7))
    for i, (c1, h1, w1_) in enumerate(coords):
        for j, (c2, h2, w2_) in enumerate(coords7):
            dh = (h1 - h2) % N_grid
            dw = (w1_ - w2_) % N_grid
            S_py7[i, j] = coeff[c2, 1] * (C_xp_u0[c1, c2] * R_pb[dh, dw]) / sig_u[c2]
    for i, (c1, h1, w1_) in enumerate(coords7):
        for j, (c2, h2, w2_) in enumerate(coords7):
            dh = (h1 - h2) % N_grid
            dw = (w1_ - w2_) % N_grid
            rho_u = np.clip((C_rgb_u_spatial[c1, c2] * R_b[dh, dw]) / (sig_u[c1] * sig_u[c2]), -1.0, 1.0)
            S_yy7[i, j] = sum(coeff[c1, n] * coeff[c2, n] * (rho_u**n) for n in range(1, N_herm + 1)) + (noise_var_xy[c1] if i == j else 0.0)
    W_w7 = W1m @ S_py7 @ np.linalg.inv(S_yy7)
    mse7 = np.sum((W_w7 @ S_yy7) * W_w7) - 2 * np.sum((W_w7 @ S_py7.T) * W1m) + tot_sig_var
    print(f"  [Ablation] 7x7 linear conv1 limit:      rel_MSE={mse7/tot_sig_var:.4f} (R^2={1-mse7/tot_sig_var:.4f})")

    if beta == 2.5:
        var_true = np.sum((W1m @ Sigma_pp) * W1m, axis=1)
        var_hat = np.sum((W_wiener @ Sigma_yy) * W_wiener, axis=1)
        cov_th = np.sum((W_wiener @ Sigma_py.T) * W1m, axis=1)
        r2_ch = (cov_th**2) / (var_true * var_hat)
        print("\n  Per-channel R^2 (beta=2.5, sorted worst to best):")
        for ch in np.argsort(r2_ch)[:12]:
            print(f"    ch {ch:2d}: R^2={r2_ch[ch]:.4f}, std_rat={np.sqrt(var_hat[ch]/var_true[ch]):.3f}, w1_l2={np.linalg.norm(w1[ch]):.2f}, w_wien_l2={np.linalg.norm(W_wiener[ch]):.2f}")

run_budget(2.0, 1/32)
run_budget(2.5, 1/32)
run_budget(3.0, 1/32)
