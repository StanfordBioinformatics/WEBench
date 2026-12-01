# WHY: Analytically compare coupled RGB-spatial Wiener vs decoupled color-exact spatial-only Wiener vs pointwise+act1, and conv2 bias/same-channel vs full MMSE, across smooth P0 and sharp/high-chroma P1 priors (weights and camera equations only).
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
A_inv = np.linalg.inv(A)
row_sums = A.sum(axis=1)

X_dc = np.column_stack([np.ones(32), -W_dc])
mu_xp = np.linalg.lstsq(X_dc, c1_b, rcond=None)[0][1:]
R_rgb0 = np.array([[1.0, 0.9505, 0.8882], [0.9505, 1.0, 0.9501], [0.8882, 0.9501, 1.0]])
s_rgb0 = np.array([1.1207, 1.1184, 1.1376]) * 0.90
Sigma0 = np.diag(s_rgb0) @ R_rgb0 @ np.diag(s_rgb0)
L0, p0 = 14.019, 1.182

# Sharp + colorful foreground prior P1 (pet eyes, ears, spots, fur edges on contrasting background!)
R_rgb1 = np.array([[1.0, 0.70, 0.55], [0.70, 1.0, 0.75], [0.55, 0.75, 1.0]])
Sigma1 = np.diag(s_rgb0) @ R_rgb1 @ np.diag(s_rgb0)
L1, p1 = 5.0, 0.90

pts35 = [(y, x) for y in [-1, 0, 1] for x in [-2, -1, 0, 1, 2]]
k = cam_blur; offs = np.arange(-5, 6); K2d_tap = np.outer(k, k)
k_conv = np.convolve(k, k); offs2 = np.arange(-10, 11); K2_conv = np.outer(k_conv, k_conv)

def sp_covs(r_fn):
    R_pp = np.array([[r_fn(y1-y2, x1-x2) for (y2,x2) in pts35] for (y1,x1) in pts35])
    R_pb = np.array([[np.sum(K2d_tap * r_fn(y1-y2-offs[:,None], x1-x2-offs[None,:])) for (y2,x2) in pts35] for (y1,x1) in pts35])
    R_bb = np.array([[np.sum(K2_conv * r_fn(y1-y2-offs2[:,None], x1-x2-offs2[None,:])) for (y2,x2) in pts35] for (y1,x1) in pts35])
    return R_pp, R_pb, R_bb

R_pp0, R_pb0, R_bb0 = sp_covs(lambda dy, dx: np.exp(-((np.hypot(dy, dx)/L0)**p0)))
R_pp1, R_pb1, R_bb1 = sp_covs(lambda dy, dx: np.exp(-((np.hypot(dy, dx)/L1)**p1)))

s_glob = np.array([1/2.1676, 1/1.5308, 1/1.6293])
B_glob = np.diag(s_glob) @ A
B_inv = np.linalg.inv(B_glob)
vn_glob = np.array([0.0477, 0.0658, 0.0617])**2

# Exact P0 and P1 45x45 covariances
C_pp0 = np.kron(Sigma0, R_pp0); C_py0 = np.kron(Sigma0 @ B_glob.T, R_pb0)
C_yy0 = np.kron(B_glob @ Sigma0 @ B_glob.T, R_bb0) + np.kron(np.diag(vn_glob), np.eye(15))
C_n0  = np.kron(np.diag(vn_glob), np.eye(15))

C_pp1 = np.kron(Sigma1, R_pp1); C_py1 = np.kron(Sigma1 @ B_glob.T, R_pb1)
C_yy1 = np.kron(B_glob @ Sigma1 @ B_glob.T, R_bb1) + np.kron(np.diag(vn_glob), np.eye(15))

# Also a PURE CHROMINANCE-EDGE prior P_chr (pure color edges, R-G and Y-B, zero lum, L=5!)
C_b = np.array([[1,1,1],[1,-1,0],[1,1,-2]], dtype=float)
C_b /= np.linalg.norm(C_b, axis=1, keepdims=True)
Sigma_chr = C_b.T @ np.diag([0.1, 1.0, 1.0]) @ C_b
C_pp_c = np.kron(Sigma_chr, R_pp1); C_py_c = np.kron(Sigma_chr @ B_glob.T, R_pb1)
C_yy_c = np.kron(B_glob @ Sigma_chr @ B_glob.T, R_bb1) + np.kron(np.diag(vn_glob), np.eye(15))

def solve_dc(Cyy, Cpy):
    D = np.kron(np.eye(3), np.ones((1, 15)))
    KKT = np.block([[Cyy, D.T], [D, np.zeros((3, 3))]])
    out = np.zeros_like(W1)
    for i in range(32):
        rhs = np.concatenate([Cpy.T @ W1[i], np.linalg.solve(B_glob.T, D @ W1[i])])
        out[i] = np.linalg.solve(KKT, rhs)[:45]
    return out

def solve_spatial_only_dc(R_bb, R_pb, lam_sp):
    """15x15 spatial-only DC-unbiased Wiener operator T_sp, combined with exact color inverse B_inv!"""
    ones = np.ones((1, 15))
    M_sp = R_bb + lam_sp * np.eye(15)
    KKT = np.block([[M_sp, ones.T], [ones, np.zeros((1, 1))]])
    T_sp = np.zeros((15, 15))
    for i in range(15):
        e_i = np.zeros(15); e_i[i] = 1.0
        rhs = np.concatenate([R_pb.T @ e_i, [1.0]])
        T_sp[:, i] = np.linalg.solve(KKT, rhs)[:15]
    T_full = np.kron(B_inv.T, T_sp)  # (45, 45)
    return W1 @ T_full.T, T_full

# Build candidate W1s to compare!
W1_pt = W1 @ np.kron(B_inv.T, np.eye(15)).T
W1_coupled = solve_dc(C_yy0, C_py0)
# Coupled with isotropic / less extreme RGB correlation (e.g. R_rgb = 0.5*R_rgb0 + 0.5*I, i.e. chroma boosted!)
Sigma_iso = np.diag(s_rgb0) @ (0.5*R_rgb0 + 0.5*np.eye(3)) @ np.diag(s_rgb0)
C_py_iso = np.kron(Sigma_iso @ B_glob.T, R_pb0)
C_yy_iso = np.kron(B_glob @ Sigma_iso @ B_glob.T, R_bb0) + np.kron(np.diag(vn_glob), np.eye(15))
W1_iso_c = solve_dc(C_yy_iso, C_py_iso)

# Coupled with sharp+colorful GSM (0.5*P0 + 0.5*P1)
W1_gsm50 = solve_dc(0.5*C_yy0 + 0.5*C_yy1, 0.5*C_py0 + 0.5*C_py1)

# Decoupled spatial-only Wiener with R_bb0 (smooth) vs R_bb1 (sharp) at various lam_sp!
# Note: in x_b space, color-unmixed noise variance is diag(B_inv @ diag(vn_glob) @ B_inv.T)
noise_b_var = np.diag(B_inv @ np.diag(vn_glob) @ B_inv.T)
print("Color-unmixed noise variance in x_b space:", np.round(noise_b_var, 4),
      "(mean=", round(noise_b_var.mean(), 4), ", std=", np.round(np.sqrt(noise_b_var), 4), ")")
# Since pixel var in x_p is ~1.02, true physical spatial NSR is ~0.045 / 1.02 ≈ 0.044!
W1_sp0_04, T_sp0_04 = solve_spatial_only_dc(R_bb0, R_pb0, 0.044)
W1_sp0_02, T_sp0_02 = solve_spatial_only_dc(R_bb0, R_pb0, 0.020)
W1_sp1_04, T_sp1_04 = solve_spatial_only_dc(R_bb1, R_pb1, 0.044)
W1_sp1_02, T_sp1_02 = solve_spatial_only_dc(R_bb1, R_pb1, 0.020)

cands = [
    ("1. Pointwise B_inv", W1_pt),
    ("2. Coupled P0 (old)", W1_coupled),
    ("3. Coupled isoRGB P0", W1_iso_c),
    ("4. Coupled 50%P0+50%P1", W1_gsm50),
    ("5. SpatialOnly P0 l=.044", W1_sp0_04),
    ("6. SpatialOnly P0 l=.020", W1_sp0_02),
    ("7. SpatialOnly P1 l=.044", W1_sp1_04),
    ("8. SpatialOnly P1 l=.020", W1_sp1_02),
]

print("\n=== CONV1 CROSS-PRIOR EVALUATION (P0:Smooth | P1:SharpColorful | P_chr:PureChromaEdge) ===")
print(f"{'Method':25s} | {'||W1||':6s} | {'P0 relMSE(r)':14s} | {'P1 relMSE(r)':14s} | {'Pchr relMSE(r)':14s} | {'noise/P0':8s}")
print("-" * 96)
for nm, Wt in cands:
    res = []
    for Cpp_e, Cpy_e, Cyy_e in [(C_pp0, C_py0, C_yy0), (C_pp1, C_py1, C_yy1), (C_pp_c, C_py_c, C_yy_c)]:
        vt = np.einsum("ij,jk,ik->i", W1, Cpp_e, W1)
        ve = np.einsum("ij,jk,ik->i", Wt, Cyy_e, Wt)
        cv = np.einsum("ij,jk,ik->i", W1, Cpy_e, Wt)
        rm = np.mean((vt - 2*cv + ve) / vt)
        cr = np.mean(cv / np.sqrt(vt * ve))
        res.append(f"{rm:.4f}({cr:.3f})")
    vt0 = np.einsum("ij,jk,ik->i", W1, C_pp0, W1)
    vn0 = np.einsum("ij,jk,ik->i", Wt, C_n0, Wt)
    print(f"{nm:25s} | {np.linalg.norm(Wt):6.2f} | {res[0]:14s} | {res[1]:14s} | {res[2]:14s} | {np.mean(vn0/vt0):8.4f}")

# Print the 3x5 spatial deconvolution kernel of SpatialOnly P1 l=.044 applied to a center delta!
print("\nCenter-tap 3x5 spatial kernel of SpatialOnly P1 (lam=0.044):")
print(np.round(T_sp1_04[:, 7].reshape(3, 5), 4))
print("Center-tap 3x5 spatial kernel of SpatialOnly P0 (lam=0.044):")
print(np.round(T_sp0_04[:, 7].reshape(3, 5), 4))
