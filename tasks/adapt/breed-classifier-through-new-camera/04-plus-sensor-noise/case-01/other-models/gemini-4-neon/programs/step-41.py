# WHY: Analytically evaluate combinations of conv1 (Coupled P0 vs Balanced isoRGB+GSM vs SpatialOnly vs Pointwise) and conv2 (bias-only vs diagonal-scale vs gentle/full MMSE) across P0, P1, and Pchr priors (weights and camera equations only).
import numpy as np
from scipy.stats import norm

cam_mix = W["cam_mix"]
cam_gain = W["cam_gain"][0]
cam_gamma = W["cam_gamma"]
cam_blur = W["cam_blur"]
cam_noise = W["cam_noise"]
c1_w = W["conv1_w"]; c1_b = W["conv1_b"]
c2_w = W["conv2_w"]; c2_b = W["conv2_b"]
W1 = c1_w.reshape(32, 45)
W2 = c2_w.reshape(64, 480)
W_dc = c1_w.sum(axis=(2, 3))
A = cam_gain * cam_mix
B_glob = np.diag([1/2.1676, 1/1.5308, 1/1.6293]) @ A
B_inv = np.linalg.inv(B_glob)
vn_glob = np.array([0.0477, 0.0658, 0.0617])**2

X_dc = np.column_stack([np.ones(32), -W_dc])
mu_xp = np.linalg.lstsq(X_dc, c1_b, rcond=None)[0][1:]
R_rgb0 = np.array([[1.0, 0.9505, 0.8882], [0.9505, 1.0, 0.9501], [0.8882, 0.9501, 1.0]])
s_rgb0 = np.array([1.1207, 1.1184, 1.1376]) * 0.90
Sigma0 = np.diag(s_rgb0) @ R_rgb0 @ np.diag(s_rgb0)
L0, p0 = 14.019, 1.182

R_rgb1 = np.array([[1.0, 0.70, 0.55], [0.70, 1.0, 0.75], [0.55, 0.75, 1.0]])
Sigma1 = np.diag(s_rgb0) @ R_rgb1 @ np.diag(s_rgb0)
L1, p1 = 5.0, 0.90

C_b = np.array([[1,1,1],[1,-1,0],[1,1,-2]], dtype=float)
C_b /= np.linalg.norm(C_b, axis=1, keepdims=True)
Sigma_chr = C_b.T @ np.diag([0.2, 1.0, 1.0]) @ C_b

pts35 = [(y, x) for y in [-1, 0, 1] for x in [-2, -1, 0, 1, 2]]
img_pts = [(y, x) for y in range(-5, 6) for x in range(-4, 5)]
n_img = len(img_pts)
pt_to_idx = {pt: i for i, pt in enumerate(img_pts)}

def build_L(W1_45):
    W1_3d = W1_45.reshape(32, 3, 3, 5)
    L = np.zeros((32, 5, 3, 3, n_img), dtype=float)
    for iky, ky in enumerate([-2, -1, 0, 1, 2]):
        for ikx, kx in enumerate([-1, 0, 1]):
            for idy, dy in enumerate([-1, 0, 1]):
                for idx, dx in enumerate([-2, -1, 0, 1, 2]):
                    L[:, iky, ikx, :, pt_to_idx[(2*ky+dy, 2*kx+dx)]] += W1_3d[:, :, idy, idx]
    return L.reshape(480, 3 * n_img)

L_true = build_L(W1)

def relu_moments_1d(mu, var):
    sig = np.sqrt(np.maximum(var, 1e-12))
    a = mu / sig
    mean = mu * norm.cdf(a) + sig * norm.pdf(a)
    sec = (mu**2 + var) * norm.cdf(a) + mu * sig * norm.pdf(a)
    return mean, np.maximum(sec - mean**2, 1e-12)

def relu_cov_exact(mu1, sig1, mu2, sig2, rho_mat, n_quad=10):
    gl_x, gl_w = np.polynomial.legendre.leggauss(n_quad)
    u = 0.5 * (gl_x + 1.0); w = 0.5 * gl_w
    a = mu1 / sig1; b = mu2 / sig2
    rho = np.clip(rho_mat, -0.999999, 0.999999)
    I = rho * np.outer(norm.cdf(a), norm.cdf(b))
    a2 = a[:, None]**2; b2 = b[None, :]**2; ab = np.outer(a, b)
    inv_2pi = 1.0 / (2.0 * np.pi)
    integ = np.zeros_like(rho)
    for uq, wq in zip(u, w):
        t = rho * uq; om = 1.0 - t**2
        integ += wq * (1.0 - uq) * (inv_2pi / np.sqrt(om)) * np.exp(-0.5 * (a2 - 2.0*t*ab + b2) / om)
    return np.outer(sig1, sig2) * (I + (rho**2) * integ)

k = cam_blur; offs = np.arange(-5, 6); K2d_tap = np.outer(k, k)
k_conv = np.convolve(k, k); offs2 = np.arange(-10, 11); K2_conv = np.outer(k_conv, k_conv)

def make_eval_prior(name, r_fn, Sigma):
    lags = np.arange(-12, 13)
    r_pp = np.array([[r_fn(dy, dx) for dx in lags] for dy in lags])
    r_pb = np.array([[np.sum(K2d_tap * r_fn(dy-offs[:,None], dx-offs[None,:])) for dx in lags] for dy in lags])
    r_bb = np.array([[np.sum(K2_conv * r_fn(dy-offs2[:,None], dx-offs2[None,:])) for dx in lags] for dy in lags])
    def get_c(pts):
        R_pp = np.array([[r_pp[y1-y2+12, x1-x2+12] for (y2,x2) in pts] for (y1,x1) in pts])
        R_pb = np.array([[r_pb[y1-y2+12, x1-x2+12] for (y2,x2) in pts] for (y1,x1) in pts])
        R_bb = np.array([[r_bb[y1-y2+12, x1-x2+12] for (y2,x2) in pts] for (y1,x1) in pts])
        return (np.kron(Sigma, R_pp), np.kron(Sigma @ B_glob.T, R_pb),
                np.kron(B_glob @ Sigma @ B_glob.T, R_bb) + np.kron(np.diag(vn_glob), np.eye(len(pts))))
    Cpp35, Cpy35, Cyy35 = get_c(pts35)
    Cpp_b, Cpy_b, Cyy_b = get_c(img_pts)
    mu_z1_t = np.repeat(c1_b + W_dc @ mu_xp, 15)
    Cz_t = L_true @ Cpp_b @ L_true.T
    sig_t = np.sqrt(np.diag(Cz_t))
    mu_a1_t, _ = relu_moments_1d(mu_z1_t, np.diag(Cz_t))
    Ca_t = relu_cov_exact(mu_z1_t, sig_t, mu_z1_t, sig_t, Cz_t / np.outer(sig_t, sig_t))
    vz2_t = np.einsum("ij,jk,ik->i", W2, Ca_t, W2)
    mz2_t = W2 @ mu_a1_t + c2_b
    return dict(name=name, Cpp35=Cpp35, Cpy35=Cpy35, Cyy35=Cyy35, Cpp_b=Cpp_b, Cpy_b=Cpy_b, Cyy_b=Cyy_b,
                mu_z1_t=mu_z1_t, sig_t=sig_t, mu_a1_t=mu_a1_t, Ca_t=Ca_t, vz2_t=vz2_t, mz2_t=mz2_t)

P0 = make_eval_prior("P0:Smooth", lambda dy, dx: np.exp(-((np.hypot(dy,dx)/L0)**p0)), Sigma0)
P1 = make_eval_prior("P1:SharpCol", lambda dy, dx: np.exp(-((np.hypot(dy,dx)/L1)**p1)), Sigma1)
Pc = make_eval_prior("Pc:ChromaEdge", lambda dy, dx: np.exp(-((np.hypot(dy,dx)/L1)**p1)), Sigma_chr)

def solve_dc(Cyy, Cpy):
    D = np.kron(np.eye(3), np.ones((1, 15)))
    KKT = np.block([[Cyy, D.T], [D, np.zeros((3, 3))]])
    out = np.zeros_like(W1)
    for i in range(32):
        rhs = np.concatenate([Cpy.T @ W1[i], np.linalg.solve(B_glob.T, D @ W1[i])])
        out[i] = np.linalg.solve(KKT, rhs)[:45]
    return out

def solve_spatial_only_dc(R_bb, R_pb, lam_sp):
    ones = np.ones((1, 15))
    KKT = np.block([[R_bb + lam_sp * np.eye(15), ones.T], [ones, np.zeros((1, 1))]])
    T_sp = np.zeros((15, 15))
    for i in range(15):
        e = np.zeros(15); e[i] = 1.0
        T_sp[:, i] = np.linalg.solve(KKT, np.concatenate([R_pb.T @ e, [1.0]]))[:15]
    return W1 @ np.kron(B_inv.T, T_sp).T

# Build 4 conv1 candidates:
W1_pt = W1 @ np.kron(B_inv.T, np.eye(15)).T
W1_p0 = solve_dc(P0["Cyy35"], P0["Cpy35"])
# Balanced GSM: 65% P0 + 35% P1 (retains P0 smooth denoising + protects sharp colorful edges!)
W1_bal = solve_dc(0.65*P0["Cyy35"] + 0.35*P1["Cyy35"], 0.65*P0["Cpy35"] + 0.35*P1["Cpy35"])
# Spatial-only P0 (lam=0.044)
R_pb0_35 = np.array([[np.sum(K2d_tap * np.exp(-((np.hypot(y1-y2-offs[:,None], x1-x2-offs[None,:])/L0)**p0))) for (y2,x2) in pts35] for (y1,x1) in pts35])
R_bb0_35 = np.array([[np.sum(K2_conv * np.exp(-((np.hypot(y1-y2-offs2[:,None], x1-x2-offs2[None,:])/L0)**p0))) for (y2,x2) in pts35] for (y1,x1) in pts35])
W1_sp0 = solve_spatial_only_dc(R_bb0_35, R_pb0_35, 0.044)

def eval_c2_pair(W1_c, W2_c, b2_c, P):
    Lc = build_L(W1_c)
    Cz_cc = Lc @ P["Cyy_b"] @ Lc.T; Cz_tc = L_true @ P["Cpy_b"] @ Lc.T
    sig_c = np.sqrt(np.diag(Cz_cc))
    mu_a1_c, _ = relu_moments_1d(P["mu_z1_t"], np.diag(Cz_cc))
    Ca_cc = relu_cov_exact(P["mu_z1_t"], sig_c, P["mu_z1_t"], sig_c, Cz_cc / np.outer(sig_c, sig_c))
    Ca_tc = relu_cov_exact(P["mu_z1_t"], P["sig_t"], P["mu_z1_t"], sig_c, Cz_tc / np.outer(P["sig_t"], sig_c))
    mz_c = W2_c @ mu_a1_c + b2_c
    vc = np.einsum("ij,jk,ik->i", W2_c, Ca_cc, W2_c)
    cv = np.einsum("ij,jk,ik->i", W2, Ca_tc, W2_c)
    rm = np.mean((P["vz2_t"] - 2*cv + vc + (mz_c - P["mz2_t"])**2) / P["vz2_t"])
    cr = np.mean(cv / np.sqrt(P["vz2_t"] * vc))
    return rm, cr

print("=== CONV2 CROSS-PRIOR TABLE (relMSE (corr)) ===")
print(f"{'Design':36s} | {'P0:Smooth':14s} | {'P1:SharpCol':14s} | {'Pc:ChromaEdge':14s} | {'||dW2||/W2':10s}")
print("-" * 100)

for c1_name, W1_c in [("Pointwise", W1_pt), ("Coupled-P0", W1_p0), ("Balanced-65P0+35P1", W1_bal), ("SpatialOnly-P0", W1_sp0)]:
    # Compute conv2 training covariances on P0 (and also test balanced P0+P1 for conv2!)
    Lc = build_L(W1_c)
    Cz_cc0 = Lc @ P0["Cyy_b"] @ Lc.T; Cz_tc0 = L_true @ P0["Cpy_b"] @ Lc.T
    sig_c0 = np.sqrt(np.diag(Cz_cc0))
    mu_a1_c0, _ = relu_moments_1d(P0["mu_z1_t"], np.diag(Cz_cc0))
    Ca_cc0 = relu_cov_exact(P0["mu_z1_t"], sig_c0, P0["mu_z1_t"], sig_c0, Cz_cc0 / np.outer(sig_c0, sig_c0))
    Ca_tc0 = relu_cov_exact(P0["mu_z1_t"], P0["sig_t"], P0["mu_z1_t"], sig_c0, Cz_tc0 / np.outer(P0["sig_t"], sig_c0))

    # Build 4 conv2 variants on P0:
    # (a) bias-only
    b2_bc = P0["mz2_t"] - W2 @ mu_a1_c0
    # (b) same-channel-only (no cross-channel mixing! block-diagonal 32 blocks of 15x15)
    M_blk = np.zeros((480, 480))
    for ch in range(32):
        sl = slice(ch*15, (ch+1)*15)
        M_blk[sl, sl] = (Ca_tc0[sl, sl] + 0.1*np.eye(15)) @ np.linalg.inv(Ca_cc0[sl, sl] + 0.1*np.eye(15))
    W2_blk = W2 @ M_blk; b2_blk = P0["mz2_t"] - W2_blk @ mu_a1_c0
    # (c) gentle full MMSE lam=0.5
    W2_l5 = (W2 @ Ca_tc0 + 0.5*W2) @ np.linalg.inv(Ca_cc0 + 0.5*np.eye(480))
    b2_l5 = P0["mz2_t"] - W2_l5 @ mu_a1_c0
    # (d) full MMSE lam=0.1 (fitted on P0)
    W2_l1 = (W2 @ Ca_tc0 + 0.1*W2) @ np.linalg.inv(Ca_cc0 + 0.1*np.eye(480))
    b2_l1 = P0["mz2_t"] - W2_l1 @ mu_a1_c0

    for c2_name, W2_u, b2_u in [("c2:biasOnly", W2, b2_bc), ("c2:sameCh(noMix)", W2_blk, b2_blk),
                                 ("c2:MMSE(l=0.5)", W2_l5, b2_l5), ("c2:MMSE(l=0.1)", W2_l1, b2_l1)]:
        r0, k0 = eval_c2_pair(W1_c, W2_u, b2_u, P0)
        r1, k1 = eval_c2_pair(W1_c, W2_u, b2_u, P1)
        rc, kc = eval_c2_pair(W1_c, W2_u, b2_u, Pc)
        dw = np.linalg.norm(W2_u - W2) / np.linalg.norm(W2)
        print(f"{c1_name+' + '+c2_name:36s} | {r0:.4f}({k0:.4f}) | {r1:.4f}({k1:.4f}) | {rc:.4f}({kc:.4f}) | {dw:10.4f}")
    print("-" * 100)
