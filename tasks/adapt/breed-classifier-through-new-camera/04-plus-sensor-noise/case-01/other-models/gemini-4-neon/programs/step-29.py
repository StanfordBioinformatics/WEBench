# WHY: Analytically check (1) conv3 Stein's-lemma activation-region gamma shifts, (2) conv2 high-freq vs low-freq variance shrinkage in Cand 7, and (3) cross-prior robustness of act2+VM and GSM/sharp-edge Wiener weighting (weights and camera equations only).
import numpy as np
from scipy.stats import norm

cam_mix = W["cam_mix"]
cam_gain = W["cam_gain"][0]
cam_gamma = W["cam_gamma"]
cam_blur = W["cam_blur"]
cam_noise = W["cam_noise"]
c1_w = W["conv1_w"]; c1_b = W["conv1_b"]
c2_w = W["conv2_w"]; c2_b = W["conv2_b"]
c3_w = W["conv3_w"]; c3_b = W["conv3_b"]
W1 = c1_w.reshape(32, 45)
W2 = c2_w.reshape(64, 480)
W3 = c3_w.reshape(96, 576)
W_dc = c1_w.sum(axis=(2, 3))
A = cam_gain * cam_mix
row_sums = A.sum(axis=1)

X_dc = np.column_stack([np.ones(32), -W_dc])
mu_xp = np.linalg.lstsq(X_dc, c1_b, rcond=None)[0][1:]
R_rgb0 = np.array([[1.0, 0.9505, 0.8882], [0.9505, 1.0, 0.9501], [0.8882, 0.9501, 1.0]])
s_rgb0 = np.array([1.1207, 1.1184, 1.1376]) * 0.90
Sigma0 = np.diag(s_rgb0) @ R_rgb0 @ np.diag(s_rgb0)
L0, p0 = 14.019, 1.182

pts35 = [(y, x) for y in [-1, 0, 1] for x in [-2, -1, 0, 1, 2]]
grid_y = np.arange(-5, 6); grid_x = np.arange(-4, 5)
img_pts = [(y, x) for y in grid_y for x in grid_x]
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
r_pp_fn = lambda dy, dx: np.exp(-((np.hypot(dy, dx) / L0) ** p0))
def r_pb_fn(dy, dx): return np.sum(K2d_tap * r_pp_fn(dy - offs[:, None], dx - offs[None, :]))
def r_bb_fn(dy, dx): return np.sum(K2_conv * r_pp_fn(dy - offs2[:, None], dx - offs2[None, :]))

MAX_LAG = 28
r_pp_tab = np.array([[r_pp_fn(dy, dx) for dx in range(-MAX_LAG, MAX_LAG+1)] for dy in range(-MAX_LAG, MAX_LAG+1)])
r_pb_tab = np.array([[r_pb_fn(dy, dx) for dx in range(-MAX_LAG, MAX_LAG+1)] for dy in range(-MAX_LAG, MAX_LAG+1)])
r_bb_tab = np.array([[r_bb_fn(dy, dx) for dx in range(-MAX_LAG, MAX_LAG+1)] for dy in range(-MAX_LAG, MAX_LAG+1)])
r_bb0 = r_bb_tab[MAX_LAG, MAX_LAG]

R_pp_b = np.array([[r_pp_tab[y1-y2+MAX_LAG, x1-x2+MAX_LAG] for (y2,x2) in img_pts] for (y1,x1) in img_pts])
R_pb_b = np.array([[r_pb_tab[y1-y2+MAX_LAG, x1-x2+MAX_LAG] for (y2,x2) in img_pts] for (y1,x1) in img_pts])
R_bb_b = np.array([[r_bb_tab[y1-y2+MAX_LAG, x1-x2+MAX_LAG] for (y2,x2) in img_pts] for (y1,x1) in img_pts])

# True conv1 & conv2 moments
mu_z1_ch = c1_b + W_dc @ mu_xp
mu_z1_t = np.repeat(mu_z1_ch, 15)
Cov_z1_t = L_true @ np.kron(Sigma0, R_pp_b) @ L_true.T
sig_z1_t = np.sqrt(np.diag(Cov_z1_t))
mu_a1_t, _ = relu_moments_1d(mu_z1_t, np.diag(Cov_z1_t))
Ca1_tt0 = relu_cov_exact(mu_z1_t, sig_z1_t, mu_z1_t, sig_z1_t, Cov_z1_t / np.outer(sig_z1_t, sig_z1_t), n_quad=12)
mu_z2_t = W2 @ mu_a1_t + c2_b
v_z2_t = np.einsum("ij,jk,ik->i", W2, Ca1_tt0, W2)
sig_z2_t = np.sqrt(v_z2_t)
alpha2 = mu_z2_t / sig_z2_t

# === 1. CHECK CONV3 ACTIVATION-REGION BRIGHTNESS/COLOR CORRELATIONS (STEIN'S LEMMA) ===
# Compute Cov(x_u_center, z2(dy, dx)) for the 9 positions of conv3 (dy, dx in {-8, 0, +8})!
c3_pts = [(dy, dx) for dy in [-8, 0, 8] for dx in [-8, 0, 8]]
# Let x_u_big be mean over the 9 conv3 centers (27x25 patch, or simpler: average of the 9 positions' x_u_bar!)
# Cov(x_u(0,0), z1(p_in_conv2_at(dy,dx))) = kron(A @ Sigma0, r_pb(0 - (y+dy), 0 - (x+dx))) @ L_true.T
Cov_u0_a2_9 = np.zeros((3, 64, 9))
for p_i, (dy_c, dx_c) in enumerate(c3_pts):
    r_pb_vec = np.array([r_pb_tab[-(y + dy_c) + MAX_LAG, -(x + dx_c) + MAX_LAG] for (y, x) in img_pts])
    Cov_u0_z1 = np.kron(A @ Sigma0, r_pb_vec[None, :]) @ L_true.T
    Cov_u0_a1 = Cov_u0_z1 * norm.cdf(mu_z1_t / sig_z1_t)[None, :]
    Cov_u0_z2 = Cov_u0_a1 @ W2.T  # (3, 64)
    # Apply Stein's lemma again at conv2 ReLU!
    Cov_u0_a2_9[:, :, p_i] = Cov_u0_z2 * norm.cdf(alpha2)[None, :]

# Mean of x_u over the 9 centers has std ~ sqrt(mean_{i,j} r_bb(pos_i - pos_j)) * std_u
R_bb_c3 = np.array([[r_bb_tab[y1-y2+MAX_LAG, x1-x2+MAX_LAG] for (y2,x2) in c3_pts] for (y1,x1) in c3_pts])
std_u_c3 = np.sqrt(np.mean(R_bb_c3) * np.diag(A @ Sigma0 @ A.T))
# By translation invariance, Cov(mean_9 x_u, z3) = W3 @ Cov(x_u(0), a2_at_shifted) averaged,
# actually exact: Cov(x_u_bar_9, a2(pos_p)) = (1/9) sum_q Cov(x_u(pos_q), a2(pos_p))
Cov_u9_a2 = np.zeros((3, 64, 9))
for p_i, (dy_p, dx_p) in enumerate(c3_pts):
    acc = np.zeros((3, 64))
    for (dy_q, dx_q) in c3_pts:
        # Cov(x_u(dy_q, dx_q), a2(dy_p, dx_p)) = Cov(x_u(0,0), a2(dy_p - dy_q, dx_p - dx_q))
        d_y, d_x = dy_p - dy_q, dx_p - dx_q
        r_pb_vec = np.array([r_pb_tab[-(y + d_y) + MAX_LAG, -(x + d_x) + MAX_LAG] for (y, x) in img_pts])
        Cov_z1 = np.kron(A @ Sigma0, r_pb_vec[None, :]) @ L_true.T
        acc += (Cov_z1 * norm.cdf(mu_z1_t / sig_z1_t)[None, :]) @ W2.T * norm.cdf(alpha2)[None, :]
    Cov_u9_a2[:, :, p_i] = acc / 9.0

Cov_u9_z3 = Cov_u9_a2.reshape(3, 576) @ W3.T  # (3, 96)
# Use exact sig_z3 ≈ 0.871 (from our earlier run; compute exact quick diagonal here via W3_dc approx or just use 0.871)
# Actually let's check using exact per-channel std from earlier? Better: estimate sig_z3 quickly!
mu_a2_t, var_a2_t = relu_moments_1d(mu_z2_t, v_z2_t)
# Note std_z3 from earlier was mean 0.871 with std(log) 0.102; approximate sig_z3 ~ 0.871 for quick rho check:
rho3_approx = Cov_u9_z3 / np.outer(std_u_c3, np.full(96, 0.871))
print("=== 1. CONV3 ACTIVATION-REGION BRIGHTNESS CORRELATIONS (96 CHANNELS) ===")
print(f"std_u_c3 / std_xu = {np.sqrt(np.mean(R_bb_c3) / r_bb0):.4f}")
print(f"|rho(x_u_bar9, z3)| median(row_max)={np.median(np.max(np.abs(rho3_approx), axis=0)):.4f}, "
      f"p90={np.percentile(np.max(np.abs(rho3_approx), axis=0), 90):.4f}, max={np.max(np.abs(rho3_approx)):.4f}")
top3 = np.argsort(np.max(np.abs(rho3_approx), axis=0))[::-1][:8]
for j in top3:
    print(f"  c3 ch {j:2d}: rho ≈ {np.round(rho3_approx[:, j], 3)}")

# === 2. INSPECT CAND 7 (act2) PER-CHANNEL CONV2 STD_RAT & HIGH-FREQ VS LOW-FREQ SHRINKAGE ===
print("\n=== 2. INSPECT CAND 7 PER-CHANNEL CONV2 STD_RAT (HIGH-FREQ vs LOW-FREQ) ===")
c7 = np.load("/work/cand_dc_act2_c2mmse_b3.npz")
c6 = np.load("/work/cand_dc_act_c2mmse_b3.npz")
c5 = np.load("/work/cand_dc_act_c2vm.npz")
W2_c7 = c7["conv2_w"].reshape(64, 480)
W2_c6 = c6["conv2_w"].reshape(64, 480)
W2_c5 = c5["conv2_w"].reshape(64, 480)
sc_vm = np.linalg.norm(W2_c5, axis=1) / np.linalg.norm(W2_c6, axis=1)
print(f"Cand 5 / Cand 6 VM scale factor per conv2 ch: min={sc_vm.min():.4f}, p10={np.percentile(sc_vm,10):.4f}, "
      f"med={np.median(sc_vm):.4f}, p90={np.percentile(sc_vm,90):.4f}, max={sc_vm.max():.4f}")
# Check correlation of sc_vm with high-freq energy of conv2 channel!
# Measure high-freq sensitivity of conv2 channel j by weight on high-freq conv1 channels (ch 15,17,23,2,9,11,5,8)
w1_dc_frac = np.array([np.sum(np.broadcast_to(c1_w[i].mean(axis=(1,2), keepdims=True), (3,3,5))**2)/np.sum(c1_w[i]**2) for i in range(32)])
c2_ch_e = np.sum(c2_w**2, axis=(2, 3))  # (64, 32)
c2_ch_e /= c2_ch_e.sum(axis=1, keepdims=True)
c2_dc_score = c2_ch_e @ w1_dc_frac
print(f"Corr(VM_scale_needed, conv2_DC_score) = {np.corrcoef(sc_vm, c2_dc_score)[0, 1]:+.4f} "
      f"(negative => high-freq edge channels shrunk MOST!!)")
for j in np.argsort(sc_vm)[::-1][:8]:
    print(f"  c2 ch {j:2d}: VM_scale={sc_vm[j]:.4f} (shrunk by {(1-1/sc_vm[j])*100:.1f}%!), c2_DC_score={c2_dc_score[j]:.3f}")

# === 3. CHECK CROSS-PRIOR SHARPNESS OF CONV1 WIENER (P0 SMOOTH vs P1 SHARP-EDGE) ===
# What happens if we use a 2-component Gaussian Scale Mixture (GSM) covariance in conv1:
#   C_pp_gsm = (1 - w_s) * C_pp(P0) + w_s * C_pp(P1_sharp)  (or simply slightly shorter L / higher sharp-edge weight)?
# Let's check analytically how much a small sharp-edge mixture w_s in {0.0, 0.15, 0.30} helps P1 vs P0!
print("\n=== 3. ANALYTICAL GSM (SMOOTH P0 + SHARP P1) CONV1 WIENER COMPARISON ===")
R_pp35_0 = np.array([[r_pp_tab[y1-y2+MAX_LAG, x1-x2+MAX_LAG] for (y2,x2) in pts35] for (y1,x1) in pts35])
R_pb35_0 = np.array([[r_pb_tab[y1-y2+MAX_LAG, x1-x2+MAX_LAG] for (y2,x2) in pts35] for (y1,x1) in pts35])
R_bb35_0 = np.array([[r_bb_tab[y1-y2+MAX_LAG, x1-x2+MAX_LAG] for (y2,x2) in pts35] for (y1,x1) in pts35])

r_pp1_fn = lambda dy, dx: np.exp(-((np.hypot(dy, dx) / 6.0) ** 0.90))
R_pp35_1 = np.array([[r_pp1_fn(y1-y2, x1-x2) for (y2,x2) in pts35] for (y1,x1) in pts35])
R_pb35_1 = np.array([[np.sum(K2d_tap * r_pp1_fn(y1-y2-offs[:,None], x1-x2-offs[None,:])) for (y2,x2) in pts35] for (y1,x1) in pts35])
R_bb35_1 = np.array([[np.sum(K2_conv * r_pp1_fn(y1-y2-offs2[:,None], x1-x2-offs2[None,:])) for (y2,x2) in pts35] for (y1,x1) in pts35])
R_rgb1 = np.array([[1.0, 0.85, 0.78], [0.85, 1.0, 0.86], [0.78, 0.86, 1.0]])
Sigma1 = np.diag(s_rgb0) @ R_rgb1 @ np.diag(s_rgb0)

s_glob = np.array([1/2.1676, 1/1.5308, 1/1.6293])
B_glob = np.diag(s_glob) @ A
vn_glob = np.array([0.0477, 0.0658, 0.0617])**2

C_pp_0 = np.kron(Sigma0, R_pp35_0); C_py_0 = np.kron(Sigma0 @ B_glob.T, R_pb35_0)
C_yy_0 = np.kron(B_glob @ Sigma0 @ B_glob.T, R_bb35_0) + np.kron(np.diag(vn_glob), np.eye(15))
C_pp_1 = np.kron(Sigma1, R_pp35_1); C_py_1 = np.kron(Sigma1 @ B_glob.T, R_pb35_1)
C_yy_1 = np.kron(B_glob @ Sigma1 @ B_glob.T, R_bb35_1) + np.kron(np.diag(vn_glob), np.eye(15))

def solve_dc(Cyy, Cpy):
    D = np.kron(np.eye(3), np.ones((1, 15)))
    KKT = np.block([[Cyy, D.T], [D, np.zeros((3, 3))]])
    out = np.zeros_like(W1)
    for k_i in range(32):
        rhs = np.concatenate([Cpy.T @ W1[k_i], np.linalg.solve(B_glob.T, D @ W1[k_i])])
        out[k_i] = np.linalg.solve(KKT, rhs)[:45]
    return out

for ws in [0.0, 0.1, 0.2, 0.35]:
    Cpy_m = (1-ws)*C_py_0 + ws*C_py_1
    Cyy_m = (1-ws)*C_yy_0 + ws*C_yy_1
    Wt = solve_dc(Cyy_m, Cpy_m)
    res = []
    for Cpp_e, Cpy_e, Cyy_e in [(C_pp_0, C_py_0, C_yy_0), (C_pp_1, C_py_1, C_yy_1)]:
        vt = np.einsum("ij,jk,ik->i", W1, Cpp_e, W1)
        ve = np.einsum("ij,jk,ik->i", Wt, Cyy_e, Wt)
        cv = np.einsum("ij,jk,ik->i", W1, Cpy_e, Wt)
        res.append(f"relMSE={np.mean((vt-2*cv+ve)/vt):.4f}(r={np.mean(cv/np.sqrt(vt*ve)):.4f})")
    print(f"  sharp_wt={ws:.2f} (||W1||={np.linalg.norm(Wt):5.2f}): P0 {res[0]} | P1 {res[1]}")
