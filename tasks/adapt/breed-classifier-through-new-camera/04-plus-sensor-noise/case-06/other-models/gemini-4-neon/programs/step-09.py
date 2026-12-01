# WHY: Refine the natural-image covariance prior from conv1_w, derive exact Mehler-Hermite camera patch moments (R_yy, R_yp, mu_y) including gamma and signal-dependent noise, compute analytical Bayes-optimal post-ReLU compensation for conv1/conv2, and inspect deeper layers.
import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize

c1w = W['conv1_w']  # (32, 3, 3, 5)
c1b = W['conv1_b']  # (32,)
c2w = W['conv2_w']  # (64, 32, 5, 3)
c2b = W['conv2_b']  # (64,)
blur = W['cam_blur']
A = W['cam_gain'][0] * W['cam_mix']
A_inv = np.linalg.inv(A)
gamma = W['cam_gamma']
noise = W['cam_noise']

# 1. Check if conv1_b correlates with w_dc (would indicate mean(p) != 0.5)
w_dc = c1w.sum(axis=(2, 3)) # (32, 3)
# Under BN: z = gamma_bn * (w.x - w.mu_x) / std + beta_bn => b_folded = beta_bn - (gamma_bn/std) * (w_dc . mu_x)
# Since w_dc already includes (gamma_bn/std), b_folded = beta_bn - w_dc . mu_x!
# Regress c1b on -w_dc to inspect implied mu_x (weight-only OLS between conv1_b and conv1_w!)
mu_x_ols, _, _, _ = np.linalg.lstsq(-w_dc, c1b, rcond=None)
r2_b = 1.0 - np.var(c1b + w_dc @ mu_x_ols) / np.var(c1b)
print("=== 1. IMPLIED MEAN PIXEL FROM conv1_b vs conv1_w (WEIGHT-ONLY) ===")
print(f"Implied mu_x = {np.round(mu_x_ols, 4)} => mu_p = 0.5 + 0.25*mu_x = {np.round(0.5 + 0.25*mu_x_ols, 4)}, R^2 = {r2_b:.4f}")
# Check individual correlations
for c, name in enumerate(['R', 'G', 'B']):
    print(f"  corr(c1b, -w_dc_{name}) = {np.corrcoef(c1b, -w_dc[:, c])[0, 1]:+.4f}")
print(f"  corr(c1b, -sum(w_dc)) = {np.corrcoef(c1b, -w_dc.sum(axis=1))[0, 1]:+.4f}")

# 2. Refine natural-image covariance prior (L, alpha_pow, rho_RG, rho_GB, rho_RB, sigma_p) from conv1_w norms
N = 128
y = np.fft.fftfreq(N) * N
x = np.fft.fftfreq(N) * N
Y, X = np.meshgrid(y, x, indexing='ij')
dist = np.sqrt(Y**2 + X**2)
coords = [(c, dy, dx) for c in range(3) for dy in [-1, 0, 1] for dx in [-2, -1, 0, 1, 2]]

# Check exponential exp(-(r/L)^p) and color correlations
print("\n=== 2. PRIOR FIT TO UNIFORM CONV1 PRE-ACT VARIANCE (WEIGHT-ONLY) ===")
best = (1e9, None)
for p_exp in [0.7, 0.85, 1.0, 1.2]:
    for L in [8.0, 12.0, 16.0, 22.0, 30.0]:
        for rho_c in [0.85, 0.90, 0.93, 0.95]:
            R_s = np.exp(- (dist / L)**p_exp)
            C_rgb = np.array([[1.0, rho_c, rho_c**1.7], [rho_c, 1.0, rho_c], [rho_c**1.7, rho_c, 1.0]])
            R_pp = np.zeros((45, 45))
            for a, (c1, y1, x1) in enumerate(coords):
                for b, (c2, y2, x2) in enumerate(coords):
                    R_pp[a, b] = C_rgb[c1, c2] * R_s[(y1 - y2) % N, (x1 - x2) % N]
            stds = np.array([np.sqrt(c1w[i].reshape(45) @ R_pp @ c1w[i].reshape(45)) for i in range(32)])
            cv = np.std(stds) / np.mean(stds)
            if cv < best[0]:
                best = (cv, (p_exp, L, rho_c, stds.mean(), R_s[0, 1], R_s[0, 2]))
print(f"Best CV={best[0]:.4f} at p_exp={best[1][0]}, L={best[1][1]}, rho_c={best[1][2]}, "
      f"mean_std={best[1][3]:.3f}, R(0,1)={best[1][4]:.4f}, R(0,2)={best[1][5]:.4f}")

# 3. EXACT MEHLER-HERMITE EXPANSION OF THE CAMERA GAMMA + NOISE EQUATIONS
print("\n=== 3. EXACT MEHLER-HERMITE EXPANSION OF CAMERA GAMMA + NOISE ===")
# Let's use L=16, p_exp=1.0, rho_c=0.92, and pixel std sigma_p = 0.25 (so var(x_p) = 1.0)
# Wait: also check sigma_p = 0.22 and 0.27!
L_use = 16.0
rho_c_use = 0.92
sigma_p = 0.25  # std of natural pixel p in [0,1] (x_p = 4*(p-0.5) has std 4*0.25 = 1.0)
R_s = np.exp(-dist / L_use)
S_s = np.real(np.fft.fft2(R_s))
fy = np.fft.fftfreq(N) * 2 * np.pi
fx = np.fft.fftfreq(N) * 2 * np.pi
FY, FX = np.meshgrid(fy, fx, indexing='ij')
k11 = np.arange(-5, 6)
H = (np.sum(blur[:, None, None] * np.cos(k11[:, None, None] * FY[None]), axis=0) *
     np.sum(blur[:, None, None] * np.cos(k11[:, None, None] * FX[None]), axis=0))
R_bp = np.real(np.fft.ifft2(H * S_s))
R_bb = np.real(np.fft.ifft2((H**2) * S_s))

C_rgb = (4 * sigma_p)**2 * np.array([[1.0, rho_c_use, rho_c_use**1.8],
                                     [rho_c_use, 1.0, rho_c_use],
                                     [rho_c_use**1.8, rho_c_use, 1.0]])
C_uu = A @ C_rgb @ A.T
C_up = A @ C_rgb

# For each channel c, compute exact marginal std of u_c and v_c in [0,1] units:
# u_c = 0.5 + 0.25 * x_{u,c}, var(x_{u,c}) = C_uu[c,c] * R_bb[0,0]
# v_c = clip(u_c + eps_c, 0, 1), where Var(eps_c | u_c) = noise[0]^2 + noise[1]^2 * u_c
# Using 1D Gauss-Hermite quadrature (64 nodes) for u_c and 16 nodes for eps_c!
# Compute exact Hermite coefficients a_{c, m} = E[x_{y,c} * He_m(Z_c)] / sqrt(m!) for m = 0..6,
# where Z_c = (v_c - 0.5) / sigma_{v,c} (exact Gaussian approximation to v_c, plus check exact E[y_c | u_c]!)
# WAIT: even cleaner! Compute Hermite expansion directly in terms of Z_u = (u_c - mu_u_c)/sigma_{u,c} AND separate the noise variance!
# Because u_c is spatially correlated (Gaussian field) and eps_c is i.i.d. pixel noise!
# Let g_c(u) = E_eps[ x_{y,c}(clip(u + eps, 0, 1)) ] (conditional mean given u)
# and var_n_c(u) = Var_eps[ x_{y,c}(clip(u + eps, 0, 1)) ] (conditional noise variance given u)
# Then for DIFFERENT pixels (s != t) OR DIFFERENT channels (c1 != c2):
#   Cov(x_{y,c1}(s), x_{y,c2}(t)) = Cov(g_{c1}(u_{c1}(s)), g_{c2}(u_{c2}(t))) = sum_{m>=1} a_{c1,m} a_{c2,m} rho_u^m !
# And for the SAME pixel AND SAME channel (s == t and c1 == c2):
#   Var(x_{y,c}(s)) = Var(g_c(u_c)) + E_u[var_n_c(u_c)] !
# WHOA! THAT IS 100% EXACT FOR SIGNAL-DEPENDENT NOISE + CLIPPING + GAMMA!!
from numpy.polynomial.hermite_e import hermegauss, hermeval

gh_z, gh_w = hermegauss(64)
gh_w = gh_w / np.sqrt(2 * np.pi) # standard normal weights summing to 1
ne_z, ne_w = hermegauss(21)
ne_w = ne_w / np.sqrt(2 * np.pi)

# Also check with mean p = 0.5 (neutral)
mu_u = np.array([0.5, 0.5, 0.5])
sigma_u = np.sqrt(np.diag(C_uu) * R_bb[0, 0]) / 4.0 # in [0,1] units
M_herm = 8
a_herm = np.zeros((3, M_herm))
noise_var_y = np.zeros(3)

for c in range(3):
    u_nodes = mu_u[c] + sigma_u[c] * gh_z
    # Clip u_nodes to valid camera range [0.5 - 0.5*row_sum, 0.5 + 0.5*row_sum]
    u_half_c = 0.5 * A[c].sum()
    u_clipped = np.clip(u_nodes, 0.5 - u_half_c, 0.5 + u_half_c)
    s_eps = np.sqrt(noise[0]**2 + noise[1]**2 * u_clipped) # (64,)
    v_grid = np.clip(u_clipped[:, None] + s_eps[:, None] * ne_z[None, :], 0.0, 1.0) # (64, 21)
    xy_grid = 4.0 * (0.5 * (2.0 * v_grid) ** gamma[c] - 0.5) # (64, 21)
    g_u = xy_grid @ ne_w # (64,)
    v_u = ((xy_grid - g_u[:, None])**2) @ ne_w # (64,)
    noise_var_y[c] = np.sum(gh_w * v_u)
    # Hermite coefficients of g_c(u) w.r.t. Z = gh_z (probabilists' Hermite He_m, normalized by sqrt(m!))
    fact = 1.0
    for m in range(M_herm):
        if m > 0:
            fact *= m
        coef_m = np.zeros(m + 1); coef_m[m] = 1.0
        He_m = hermeval(gh_z, coef_m) / np.sqrt(fact)
        a_herm[c, m] = np.sum(gh_w * g_u * He_m)
    print(f"Ch {c}: sigma_u={sigma_u[c]:.4f}, E[x_y]={a_herm[c,0]:+.4f}, "
          f"a1={a_herm[c,1]:.4f} (eff_slope_dy/du={a_herm[c,1]/(4*sigma_u[c]):.4f} vs gamma={gamma[c]:.4f}), "
          f"a2={a_herm[c,2]:+.4f}, a3={a_herm[c,3]:+.4f}, std_noise_xy={np.sqrt(noise_var_y[c]):.4f}")

# Build EXACT 45x45 R_yy, R_yp, R_pp using Mehler's formula!
R_pp = np.zeros((45, 45))
R_yy = np.zeros((45, 45))
R_yp = np.zeros((45, 45))
mu_y_vec = np.zeros(45)
std_xu = 4.0 * sigma_u # std of x_u = 4*(u-0.5)

for a, (c1, y1, x1) in enumerate(coords):
    mu_y_vec[a] = a_herm[c1, 0]
    for b, (c2, y2, x2) in enumerate(coords):
        dy = (y1 - y2) % N
        dx = (x1 - x2) % N
        R_pp[a, b] = C_rgb[c1, c2] * R_s[dy, dx]
        # Correlation of x_u(a) and x_u(b)
        rho_u = (C_uu[c1, c2] * R_bb[dy, dx]) / (std_xu[c1] * std_xu[c2])
        # Mehler sum m = 1..M_herm-1
        cov_g = sum(a_herm[c1, m] * a_herm[c2, m] * (rho_u ** m) for m in range(1, M_herm))
        R_yy[a, b] = cov_g + (noise_var_y[c1] if a == b else 0.0)
        # Cross-cov Cov(g_{c1}(u_{c1}(a)), x_{p,c2}(b)) = a_{c1, 1} * Cov(u_{c1}(a)/sigma_{u,c1}, x_{p,c2}(b))
        # = (a_{c1, 1} / std_xu[c1]) * C_up[c1, c2] * R_bp[dy, dx]
        R_yp[a, b] = (a_herm[c1, 1] / std_xu[c1]) * C_up[c1, c2] * R_bp[dy, dx]

# Check PSD of joint [R_yy, R_yp; R_yp.T, R_pp]
eigs_j = np.linalg.eigvalsh(np.block([[R_yy, R_yp], [R_yp.T, R_pp]]))
print(f"Exact Mehler joint cov min/max eig: {eigs_j[0]:.6f} / {eigs_j[-1]:.4f}")

# Solve exact Mehler-Wiener for all 32 conv1 channels!
W_src_mat = c1w.reshape(32, 45).T # (45, 32)
RHS = R_yp @ W_src_mat
W_mehler = np.linalg.solve(R_yy, RHS) # (45, 32)
vars_src = np.sum(W_src_mat * (R_pp @ W_src_mat), axis=0)
vars_est = np.sum(W_mehler * RHS, axis=0)
mses_mehler = vars_src - vars_est
rhos = np.sqrt(np.clip(vars_est / vars_src, 0, 1))
print(f"Exact Mehler-Wiener (incl. gamma + blur + noise) overall relRMSE = {np.sqrt(mses_mehler.sum()/vars_src.sum()):.4f}")
print(f"  min rho = {rhos.min():.4f} (ch {np.argmin(rhos)}), median rho = {np.median(rhos):.4f}, max rho = {rhos.max():.4f}")

# Compare DC gain of Mehler-Wiener vs pure linear A_inv * diag(1/eff_slope)!
# Specifically check ch 1, 23, 31, 0, 25, 30!
print("\n=== 4. BAYES-OPTIMAL POST-RELU COMPENSATION (conv1_b, conv2_b) ===")
# For each conv1 channel i, compute:
#  - True post-ReLU mean mu_true = E[ReLU(Z)], Z ~ N(b_i, std_src^2)
#  - Naive Wiener post-ReLU mean mu_naive = E[ReLU(Z_hat)], Z_hat ~ N(b_i, (rho*std_src)^2)
#  - Optimal ReLU+offset (alpha, delta, c) minimizing E[(alpha*ReLU(Z_hat + delta) + c - g(Z_hat))^2]
#    where g(u) = s_e * phi(u/s_e) + u * Phi(u/s_e), s_e = sqrt(1-rho^2)*std_src
c_offsets = np.zeros(32)
deltas = np.zeros(32)
alphas = np.zeros(32)
mu_deficit = np.zeros(32)

for i in range(32):
    s_src = np.sqrt(vars_src[i])
    s_est = rhos[i] * s_src
    s_err = np.sqrt(max(1e-12, 1.0 - rhos[i]**2)) * s_src
    b_i = c1b[i]
    mu_true = s_src * norm.pdf(b_i / s_src) + b_i * norm.cdf(b_i / s_src)
    mu_naive = s_est * norm.pdf(b_i / s_est) + b_i * norm.cdf(b_i / s_est)
    mu_deficit[i] = mu_true - mu_naive
    # Exact 1D Gauss-Hermite fit of alpha*ReLU(u + delta) + c to g(u) for u ~ N(b_i, s_est^2)
    u_pts = b_i + s_est * gh_z
    g_pts = s_err * norm.pdf(u_pts / s_err) + u_pts * norm.cdf(u_pts / s_err)
    # Optimize delta by grid/minimize (for fixed delta, (alpha, c) is exact weighted OLS!)
    def loss_delta(d):
        r = np.maximum(0.0, u_pts + d)
        X = np.column_stack([r, np.ones_like(r)])
        wX = X * np.sqrt(gh_w)[:, None]
        wg = g_pts * np.sqrt(gh_w)
        coef, _, _, _ = np.linalg.lstsq(wX, wg, rcond=None)
        if coef[0] < 0: coef[0] = 0
        pred = X @ coef
        return np.sum(gh_w * (pred - g_pts)**2)
    res = minimize(lambda x: loss_delta(x[0]), [0.0], method='Nelder-Mead')
    d_opt = res.x[0]
    r = np.maximum(0.0, u_pts + d_opt)
    X = np.column_stack([r, np.ones_like(r)])
    coef, _, _, _ = np.linalg.lstsq(X * np.sqrt(gh_w)[:, None], g_pts * np.sqrt(gh_w), rcond=None)
    alphas[i], c_offsets[i] = coef[0], coef[1]
    deltas[i] = d_opt

# Check how big the resulting conv2_b shift is!
c2_dc = c2w.sum(axis=(2, 3)) # (64, 32)
db2_naive_mean = c2_dc @ mu_deficit
db2_bayes_c = c2_dc @ c_offsets
print("mu_deficit (mu_true - mu_naive) stats: min={:.4f}, median={:.4f}, max={:.4f}".format(
    mu_deficit.min(), np.median(mu_deficit), mu_deficit.max()))
print("Bayes optimal alphas: min={:.3f}, median={:.3f}, max={:.3f}".format(alphas.min(), np.median(alphas), alphas.max()))
print("Bayes optimal deltas: min={:.3f}, median={:.3f}, max={:.3f}".format(deltas.min(), np.median(deltas), deltas.max()))
print("Bayes optimal c_offs: min={:.3f}, median={:.3f}, max={:.3f}".format(c_offsets.min(), np.median(c_offsets), c_offsets.max()))
print("Resulting conv2_b shift ||db2_naive_mean|| = {:.4f} (max={:.4f}), ||db2_bayes_c|| = {:.4f} (max={:.4f}), vs ||conv2_b|| = {:.4f}".format(
    np.linalg.norm(db2_naive_mean), np.max(np.abs(db2_naive_mean)),
    np.linalg.norm(db2_bayes_c), np.max(np.abs(db2_bayes_c)),
    np.linalg.norm(c2b)))
for i in [0, 1, 3, 5, 23, 25, 30, 31]:
    print(f"  ch {i:2d}: rho={rhos[i]:.3f}, mu_def={mu_deficit[i]:+.3f}, alpha={alphas[i]:.3f}, delta={deltas[i]:+.3f}, c={c_offsets[i]:+.3f}")
