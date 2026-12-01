# WHY: Diagnose the exact structure of W128 (in-rowspace and orthogonal parts) in the controlled 128-dim ReLU world, test analytic Sigma_h^{-1} ReLU-convexity formulas, and test bias sensitivity to unknown mu_bar.
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
Wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
bc = fc2_b - fc2_b.mean()
redirect = W['redirect'].astype(int)
src, dst = redirect[:, 0], redirect[:, 1]
pair_of = np.zeros(20, dtype=int)
for k, (s, t) in enumerate(redirect):
    pair_of[s] = k
    pair_of[t] = k

A_M = np.zeros((10, 20)); A_D = np.zeros((10, 20))
for k, (s, t) in enumerate(redirect):
    A_M[k, s] = 0.5; A_M[k, t] = 0.5; A_D[k, s] = -0.5; A_D[k, t] = 0.5

def relu_cov(Sigma_u):
    d = np.sqrt(np.maximum(np.diag(Sigma_u), 1e-12))
    rho = np.clip(Sigma_u / np.outer(d, d), -1.0, 1.0)
    K = (np.sqrt(np.maximum(1.0 - rho**2, 0.0)) + rho * (np.pi / 2.0 + np.arcsin(rho)) - 1.0) / (2.0 * np.pi)
    return np.outer(d, d) * K

def g_relu(m, s):
    a = m / (s + 1e-12)
    return m * norm.cdf(a) + s * norm.pdf(a)

U1, S1, Vt1 = np.linalg.svd(fc1_w)

# Recreate the exact same controlled 128-dim ReLU experiment
Sig_u_raw = fc1_w @ fc1_w.T + 0.15 * np.eye(128)
Sig_u = Sig_u_raw * (1.15 / np.mean(np.diag(Sig_u_raw)))
Sig_h_th = relu_cov(Sig_u)
mean_gh = np.mean(np.diag(Wc @ Sig_h_th @ Wc.T))
Sig_u = Sig_u * (2.0 / mean_gh)
evals_u, evecs_u = np.linalg.eigh(Sig_u)
L_u = evecs_u @ np.diag(np.sqrt(np.maximum(evals_u, 0.0)))
Sig_h_th = relu_cov(Sig_u)
s_u_diag = np.sqrt(np.diag(Sig_u))
p_act0 = np.clip(norm.cdf(fc1_b / s_u_diag), 0.15, 0.95)
Mu_u = np.array([(2.0 * (Sig_h_th @ Wc[v])) / p_act0 for v in range(20)])

rng = np.random.default_rng(2028)
def sample_relu(n_per_breed):
    H_l, y_l, u_l = [], [], []
    for v in range(20):
        u_v = fc1_b[None, :] + Mu_u[v][None, :] + rng.standard_normal((n_per_breed, 128)) @ L_u.T
        H_l.append(np.maximum(u_v, 0.0))
        y_l.append(np.full(n_per_breed, pair_of[v], dtype=int))
        u_l.append(np.full(n_per_breed, v, dtype=int))
    return np.vstack(H_l), np.concatenate(y_l), np.concatenate(u_l)

H_tr1, y_tr1, u_tr1 = sample_relu(500)
H_tr2, y_tr2, u_tr2 = sample_relu(500)
H_te,  y_te,  u_te  = sample_relu(1000)

def fit_mlr(X_tr, y_tr_in, K=10, l2=1e-3):
    d = X_tr.shape[1]
    def obj(th):
        Wk = th[:K*d].reshape(K, d); bk = th[K*d:]
        lg = X_tr @ Wk.T + bk[None, :]; lg -= lg.max(axis=1, keepdims=True)
        ex = np.exp(lg); pr = ex / ex.sum(axis=1, keepdims=True)
        n = len(y_tr_in)
        loss = -np.mean(np.log(pr[np.arange(n), y_tr_in] + 1e-15)) + 0.5 * l2 * np.sum(Wk**2)
        pr[np.arange(n), y_tr_in] -= 1.0
        return loss, np.concatenate([((pr.T @ X_tr) / n + l2 * Wk).ravel(), pr.mean(axis=0)])
    res = minimize(obj, np.zeros(K*d + K), jac=True, method='L-BFGS-B', options={'maxiter': 300})
    return res.x[:K*d].reshape(K, d), res.x[K*d:]

W20, b20 = fit_mlr(H_tr1, u_tr1, K=20, l2=1e-3)
W128, b128 = fit_mlr(H_tr2, y_tr2, K=10, l2=1e-3)
W20c = W20 - W20.mean(axis=0, keepdims=True)
b20c = b20 - b20.mean()
W128c = W128 - W128.mean(axis=0, keepdims=True)
Q20, _, _ = np.linalg.svd(W20c.T, full_matrices=False); Q20 = Q20[:, :19]
P20_orth = np.eye(128) - Q20 @ Q20.T

# ===== 1. Decompose W128c into rowspace(W20c) and orth(W20c) and analyze BOTH parts! =====
# Express W128_in = A_ref @ W20c (with row sums of A_ref = 0? No, normalize scale so mean(A_ref[k, s_k] + A_ref[k, t_k]) = 1!)
A_ref_raw = W128c @ np.linalg.pinv(W20c)  # (10, 20), rows sum to 0
# Scale A_ref so mean_k (A[k, s] + A[k, t]) = 1 -> wait: adding constant c_row to row k doesn't change A @ W20c!
# So shift each row k by 1/20 so row sums = 1? First scale by s_ref so own-pair sum averages 1!
own_sums = np.array([A_ref_raw[k, src[k]] + A_ref_raw[k, dst[k]] for k in range(10)])
# Note: shifting row by a doesn't change A@W20c, so measure own_sums - mean_row (mean_row = 0 already!)
scale_ref = 1.0 / np.mean(own_sums)
W128_sc = W128c * scale_ref
b128_sc = (b128 - b128.mean()) * scale_ref
A_ref = A_ref_raw * scale_ref + 0.05  # row sums = 1 (shifted by 1/20)
print(f"Scale factor to match A_M (own-pair sum ~ 1): scale_ref = {scale_ref:.3f} (so W128 is {1/scale_ref:.2f}x W20 scale)")
print("A_ref own-pair entries (A[s], A[t], sum) and off-pair max|A|:")
for k, (s, t) in enumerate(redirect):
    off = np.delete(A_ref[k] - 0.05, [s, t])
    print(f"  p{k} ({s:2d}->{t:2d}): A[s]={A_ref[k,s]-0.05:+.3f}, A[t]={A_ref[k,t]-0.05:+.3f}, sum={A_ref[k,s]+A_ref[k,t]-0.1:+.3f} | max|off|={np.max(np.abs(off)):.3f}")

# Check what W128_orth = W128_sc @ P20_orth correlates with!
W128_orth = W128_sc @ P20_orth
print(f"\n||W128_in||_F = {np.linalg.norm(W128_sc @ Q20):.3f}, ||W128_orth||_F = {np.linalg.norm(W128_orth):.3f}")

# Build analytical weight-only proxies for W128_orth (using ONLY W20, fc1_w, fc1_b!)
Sig_fc1_r = relu_cov(fc1_w @ fc1_w.T)
Sig_fc1_05 = U1 @ np.diag((S1**2 + 0.1)**0.5) @ U1.T
Sig_fc1_l = fc1_w @ fc1_w.T + 0.1 * np.eye(128)
s_fc1 = np.sqrt(np.diag(Sig_fc1_l))

# Estimate scalar G_est from W20's own LDA bias identity!
h_m_est = H_tr1.mean()  # scalar mean(h)
y_w20 = W20c @ (np.ones(128) * h_m_est) + b20c; y_w20 -= y_w20.mean()
G_r = W20c @ Sig_fc1_r @ W20c.T
gd = np.diag(G_r); gc = gd - gd.mean()
alpha_r = -2.0 * (y_w20 @ gc) / (gc @ gc)
S_h_est = Sig_fc1_r * alpha_r
G_est = W20c @ S_h_est @ W20c.T

# Test several exact analytic candidates for W_orth!
D20 = W20c[dst] - W20c[src]            # (10, 128)
M20 = 0.5 * (W20c[dst] + W20c[src])    # (10, 128)
# Pre-ReLU shift proxy: Delta_v = 2 * S_h_est @ W20c[v] (since p_act ~ 0.5)
Delta_est = (2.0 * S_h_est @ W20c.T).T # (20, 128)
# Wait: scale s_fc1 to match sqrt(diag(2 * Sig_u)) consistent with S_h_est (var(relu(u)) ~ 0.34 s^2)
s_u_est = np.sqrt(np.diag(S_h_est) / 0.3408)
# Exact Jensen excess in h-space: e_k = 0.5*(g(u0+Delta_s) + g(u0+Delta_t)) - g(u0 + 0.5*(Delta_s+Delta_t))
E_exact = np.zeros((10, 128))
for k, (s, t) in enumerate(redirect):
    ms = fc1_b + Delta_est[s]
    mt = fc1_b + Delta_est[t]
    E_exact[k] = 0.5 * (g_relu(ms, s_u_est) + g_relu(mt, s_u_est)) - g_relu(0.5*(ms + mt), s_u_est)

# Also check E_total_nonlin = 0.5*(g(m_s) + g(m_t)) - g(u0) (contains BOTH pair-avg curvature and pair-diff curvature!)
E_tot = np.zeros((10, 128))
for k, (s, t) in enumerate(redirect):
    ms = fc1_b + Delta_est[s]
    mt = fc1_b + Delta_est[t]
    E_tot[k] = 0.5 * (g_relu(ms, s_u_est) + g_relu(mt, s_u_est)) - g_relu(fc1_b, s_u_est)

# Also check coordinate-wise max(ws, wt) - 0.5*(ws + wt) = 0.5*|wt - ws|
# And check Sigma_h^{-1} applied to E_exact and E_tot (with different ridge levels!)
print("\n=== Correlation of analytic weight-only W_orth formulas with true W128_orth (10 x 128 in ker(W20)) ===")
S_h_n = Sig_fc1_r / (np.trace(Sig_fc1_r) / 128.0)

orth_cands = []
for name, E_mat in [
    ("0.5*|wt-ws|", 0.5 * np.abs(D20)),
    ("(wt-ws)^2", D20**2),
    ("E_exact (Jensen excess)", E_exact),
    ("E_tot (full ReLU mean)", E_tot),
    ("S_h^{-1} E_exact (r=0.05)", np.linalg.solve(S_h_n + 0.05*np.eye(128), E_exact.T).T),
    ("S_h^{-1} E_exact (r=0.20)", np.linalg.solve(S_h_n + 0.20*np.eye(128), E_exact.T).T),
    ("S_h^{-1} E_exact (r=0.50)", np.linalg.solve(S_h_n + 0.50*np.eye(128), E_exact.T).T),
    ("S_h^{-1} E_tot   (r=0.20)", np.linalg.solve(S_h_n + 0.20*np.eye(128), E_tot.T).T),
    ("S_h^{-1} E_tot   (r=0.50)", np.linalg.solve(S_h_n + 0.50*np.eye(128), E_tot.T).T),
    ("S_h^{-1} (D_u^2/s) (r=0.2)", np.linalg.solve(S_h_n + 0.20*np.eye(128), (((Delta_est[dst]-Delta_est[src])**2)/s_u_est[None,:]).T).T),
    ("True_Sh^{-1} E_exact", np.linalg.solve(Sig_h_th + 0.05*np.eye(128), E_exact.T).T),
]:
    Ec = E_mat - E_mat.mean(axis=0, keepdims=True)
    Eo = Ec @ P20_orth
    r = np.corrcoef(W128_orth.ravel(), Eo.ravel())[0, 1]
    opt_c = (W128_orth.ravel() @ Eo.ravel()) / (Eo.ravel() @ Eo.ravel())
    orth_cands.append((name, Eo, opt_c))
    print(f"  {name:28s}: corr={r:+.4f} | opt_scale={opt_c:+.3f} | ||opt*Eo||/||W128_orth||={abs(opt_c)*np.linalg.norm(Eo)/np.linalg.norm(W128_orth):.3f}")

# WAIT A SECOND! Check what happens if we ALSO include the EXACT 128-dim heteroscedastic ReLU covariance effect!
# Namely: what is the true class mean difference in H_tr1 projected onto P20_orth?!
mu_H_true = np.array([H_tr1[u_tr1 == v].mean(axis=0) for v in range(20)])
mu_C_true = 0.5 * (mu_H_true[src] + mu_H_true[dst])
mu_C_orth = (mu_C_true - mu_C_true.mean(axis=0, keepdims=True)) @ P20_orth
Cov_w_true = np.cov(H_tr1 - mu_H_true[u_tr1], rowvar=False)
w_lda_true_orth = (np.linalg.solve(Cov_w_true + 1e-3*np.eye(128), (mu_C_true - mu_C_true.mean(0)).T).T) @ P20_orth
print(f"\nDiagnostic check (using H_tr1 means/cov only to understand W128_orth mechanism!):")
print(f"  corr(W128_orth, true mu_C_orth)                = {np.corrcoef(W128_orth.ravel(), mu_C_orth.ravel())[0,1]:+.4f}")
print(f"  corr(W128_orth, true Cov_w^{-1} mu_C_orth)     = {np.corrcoef(W128_orth.ravel(), w_lda_true_orth.ravel())[0,1]:+.4f}")
print(f"  corr(E_exact_orth, true mu_C_orth)             = {np.corrcoef(((E_exact-E_exact.mean(0))@P20_orth).ravel(), mu_C_orth.ravel())[0,1]:+.4f}")
print(f"  corr(E_tot_orth,   true mu_C_orth)             = {np.corrcoef(((E_tot-E_tot.mean(0))@P20_orth).ravel(), mu_C_orth.ravel())[0,1]:+.4f}")

# Check test accuracy of combining clean LDA/PairCE + analytic E_exact / S_h^{-1} E_exact!
is_src = np.isin(u_te, src); is_dst = ~is_src
r128 = (np.argmax(H_te @ W128.T + b128[None, :], axis=1) == y_te).astype(float)

def eval_c(name, W10, b10):
    c_ok = (np.argmax(H_te @ W10.T + b10[None, :], axis=1) == y_te).astype(float)
    ds = 100 * (c_ok[is_src] - r128[is_src]).mean()
    dd = 100 * (c_ok[is_dst] - r128[is_dst]).mean()
    ses = 100 * (c_ok[is_src] - r128[is_src]).std(ddof=1) / np.sqrt(500.0)
    sed = 100 * (c_ok[is_dst] - r128[is_dst]).std(ddof=1) / np.sqrt(500.0)
    print(f"  {name:38s}: acc={100*c_ok[is_src].mean():5.1f}/{100*c_ok[is_dst].mean():5.1f} | d={ds:+5.1f}/{dd:+5.1f} | CI95={ds-1.96*ses:+5.1f}/{dd-1.96*sed:+5.1f}")

def make_lda(G, gamma):
    C = np.linalg.solve(np.eye(10)/gamma + A_D@G@A_D.T, A_D@G@A_M.T)
    A = A_M - C.T @ A_D
    c = 0.5 * (A @ np.diag(G) - np.diag(A_M @ G @ A.T)); c -= c.mean()
    return A, c

# Analytic mu_h_bar = g_relu(fc1_b, s_u_est) scaled to match h_m_est!
mu_bar_analytic = g_relu(fc1_b, s_u_est)
mu_bar_analytic = mu_bar_analytic * (h_m_est / mu_bar_analytic.mean())

print("\n=== Test Accuracy of Analytic Candidates vs Full 128-dim MLR W128 ===")
for gam in [0.03, 0.06, 0.10]:
    Al, cl = make_lda(G_est, gam)
    eval_c(f"LDA(G_est={np.mean(np.diag(G_est)):.1f}, g={gam})", Al @ W20, Al @ b20 + cl)

Al, cl = make_lda(G_est, 0.06)
# Test adding analytic S_h^{-1} E_exact (scaled analytically by 1/alpha_r = 1/scale!)
# Wait: Check the EXACT analytical coefficient of S_h^{-1} E_exact!!
# Since W20_v = S_h_est^{-1} (mu_{h, v} - mu_bar), a mean shift E_exact in h-space corresponds to weight shift:
#   W_orth = S_h_est^{-1} E_exact   (EXACT COEFFICIENT = 1.0, NO TUNABLE PARAMETER!!)
# Let's check what 1.0 * (S_h_est + ridge)^{-1} E_exact gives!!
for ridge_frac in [0.1, 0.25, 0.5]:
    ridge = ridge_frac * np.mean(np.diag(S_h_est))
    W_ex_raw = np.linalg.solve(S_h_est + ridge * np.eye(128), E_exact.T).T
    W_ex_o = (W_ex_raw - W_ex_raw.mean(axis=0, keepdims=True)) @ P20_orth
    for coeff in [0.5, 1.0, 1.5, 2.0]:
        W_tot = Al @ W20 + coeff * W_ex_o
        # Bias correction for W_ex_o: -W_ex_o @ mu_bar_analytic (plus quadratic? Check!)
        b_tot = Al @ b20 + cl - coeff * (W_ex_o @ mu_bar_analytic)
        eval_c(f"LDA(.06)+{coeff:.1f}*Sh^-1(r={ridge_frac})E_ex", W_tot, b_tot)
