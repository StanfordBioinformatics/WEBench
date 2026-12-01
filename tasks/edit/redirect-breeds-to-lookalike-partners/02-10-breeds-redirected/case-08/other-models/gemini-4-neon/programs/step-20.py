# WHY: Test ReLU-convexity out-of-rowspace predictors ((wt-ws)^2 vs |wt-ws| vs Delta_u^2) on Pass 1, and construct a properly calibrated 128-dim ReLU world (where original fc2 is optimal for 20 breeds) to measure 128-dim vs 19-dim MLR and evaluate our weight-only candidates.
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

Qw, _, _ = np.linalg.svd(Wc.T, full_matrices=False)
Qw = Qw[:, :19]
P_orth = np.eye(128) - Qw @ Qw.T
U1, S1, Vt1 = np.linalg.svd(fc1_w)

# ===== 1. Compare |wt - ws|, (wt - ws)^2, and Sigma_u-mapped (Delta_t - Delta_s)^2 on Pass 1 =====
p1 = np.load("/work/pass_1.npz")
h_nat = p1["source__fc1"][1:]
z_nat = p1["source__outputs"][1:]
z_nat = z_nat - z_nat.mean(axis=1, keepdims=True)
h_unit = h_nat / np.linalg.norm(h_nat, axis=1, keepdims=True)
z_unit = z_nat / np.linalg.norm(h_nat, axis=1, keepdims=True)

lse_p1 = np.column_stack([np.logaddexp(z_nat[:, s], z_nat[:, t]) for s, t in redirect])
lse_p1 -= lse_p1.mean(axis=1, keepdims=True)
avg_p1 = np.column_stack([0.5 * (z_nat[:, s] + z_nat[:, t]) for s, t in redirect])
avg_p1 -= avg_p1.mean(axis=1, keepdims=True)
res_p1 = lse_p1 - avg_p1
res_dyn = res_p1 - res_p1.mean(axis=0, keepdims=True)

targ_u = np.column_stack([0.5 * np.abs(z_unit[:, t] - z_unit[:, s]) for s, t in redirect])
targ_uc = targ_u - targ_u.mean(axis=1, keepdims=True)
targ_u_dyn = targ_uc - targ_uc.mean(axis=0, keepdims=True)

# Different weight-only out-of-rowspace feature candidates (10, 128)
Sigma_u_fc1 = fc1_w @ fc1_w.T
s_u = np.sqrt(np.diag(Sigma_u_fc1))
D_w = np.array([Wc[t] - Wc[s] for s, t in redirect])              # (10, 128)
D_u = D_w @ Sigma_u_fc1                                           # (10, 128) = pre-ReLU diff directions
D_u_sqrt = D_w @ (U1 @ np.diag((S1**2 + 0.1)**0.5) @ U1.T)

cands_orth = [
    ("|wt - ws|",                np.abs(D_w)),
    ("(wt - ws)^2",              D_w**2),
    ("|wt - ws|^1.5",            np.abs(D_w)**1.5),
    ("|Delta_u(fc1)|",           np.abs(D_u)),
    ("Delta_u(fc1)^2 / s_u",     (D_u**2) / s_u[None, :]),
    ("|Delta_u(fc1^0.5)|",       np.abs(D_u_sqrt)),
    ("Delta_u(fc1^0.5)^2 / s_u", (D_u_sqrt**2) / s_u[None, :]),
    ("wt^2 + ws^2 (relu bias)",  Wc[dst]**2 + Wc[src]**2),
    ("|wt| + |ws|",              np.abs(Wc[dst]) + np.abs(Wc[src])),
]

print("=== Pass 1 correlation of out-of-rowspace predictors with dynamic (logsumexp - avg) ===")
for name, V in cands_orth:
    Vc = V - V.mean(axis=0, keepdims=True)
    Vo = Vc @ P_orth
    sc_u = h_unit @ Vo.T
    sc_uc = sc_u - sc_u.mean(axis=1, keepdims=True)
    sc_u_dyn = sc_uc - sc_uc.mean(axis=0, keepdims=True)
    c_u = np.corrcoef(sc_u_dyn.ravel(), targ_u_dyn.ravel())[0, 1]

    sc_r = h_nat @ Vo.T
    sc_r_dyn = sc_r - sc_r.mean(axis=0, keepdims=True)
    c_r = np.corrcoef(sc_r_dyn.ravel(), res_dyn.ravel())[0, 1]
    print(f"  {name:26s}: corr_norm_dyn={c_u:+.3f} | corr_raw_lse_dyn={c_r:+.3f}")

# ===== 2. Properly Calibrated 128-dim ReLU World (where original fc2 IS balanced & near-optimal for the 20 breeds!) =====
# Why was Part 3 uncalibrated earlier? Because fc2_b wasn't balanced with E[h]!
# Let's build a 128-dim ReLU world where:
#   - u | (y=v) ~ N(u0 + Delta_v, Sigma_u) with h = relu(u)
#   - u0 is chosen so that E_all[h] matches the exact real-world LDA balance (Wc @ E[h] + bc ~ -0.5 * diag(G))
#   - Delta_v is chosen so that original 20-class classifier (fc2_w, fc2_b) is actually optimal (~65% acc, balanced across all 20 breeds)!
print("\n=== Calibrated 128-dim ReLU World (original fc2 is balanced & calibrated for 20 breeds!) ===")
def relu_mean_var(mu, sig):
    a = mu / (sig + 1e-12)
    m = mu * norm.cdf(a) + sig * norm.pdf(a)
    m2 = (mu**2 + sig**2) * norm.cdf(a) + mu * sig * norm.pdf(a)
    return m, np.maximum(m2 - m**2, 1e-12)

def relu_cov(Sigma_u):
    d = np.sqrt(np.maximum(np.diag(Sigma_u), 1e-12))
    rho = np.clip(Sigma_u / np.outer(d, d), -1.0, 1.0)
    K = (np.sqrt(np.maximum(1.0 - rho**2, 0.0)) + rho * (np.pi / 2.0 + np.arcsin(rho)) - 1.0) / (2.0 * np.pi)
    return np.outer(d, d) * K

# Build realistic Sigma_u: fc1_w @ fc1_w.T + small bulk floor, scaled so post-ReLU mean(var(h)) ~ 0.41
Sig_u_raw = fc1_w @ fc1_w.T + 0.15 * np.eye(128)
Sig_u = Sig_u_raw * (1.15 / np.mean(np.diag(Sig_u_raw)))
evals_u, evecs_u = np.linalg.eigh(Sig_u)
L_u = evecs_u @ np.diag(np.sqrt(np.maximum(evals_u, 0.0)))
Sig_h_th = relu_cov(Sig_u)
G_h_th = Wc @ Sig_h_th @ Wc.T

# Calibrate u0 (near fc1_b) so that Wc @ E[relu(N(u0, Sig_u))] + bc == -0.5 * scale_s * (diag(G_h_th) - mean)
# AND choose Delta_v = scale_s * (Sig_u @ Wc[v]) / 0.5 so that post-ReLU mean shift E[h|v] - E[h] ~ scale_s * Sig_h_th @ Wc[v]!
s_u_diag = np.sqrt(np.diag(Sig_u))
# Choose scale_s so original 20-class accuracy is ~65% (like W4/W3)
# Remember: G_h_th has mean diag ~ 1.0; scaling by ~4.0/beta -> let's target mean diag(G_S) ~ 4.0 and beta ~ 0.6 => SNR ~ 6.7!
mean_gh = np.mean(np.diag(G_h_th))
scale_s = 4.0 / mean_gh  # so S = scale_s * Sig_h_th has mean diag(G_S) = 4.0!
# Wait: E[relu(u0 + d)] - E[relu(u0)] ~ Phi(u0/s_u) * d ~ 0.5 * d.
# Wait: for beta = 0.6, mu_h_v - mu_h_bar = (1/0.6) * Sig_h_th @ Wc[v] -> let's test beta_w = 0.6 (scale = 4.0 / 0.6 / mean_gh? No:
# Under LDA: Var_within(z_v) = (Wc Sig_h Wc^T)_vv = G_h_th[v,v] (scale ~ 1.0!).
# If we want mean(G_S) = 4.0 and beta = 0.5, then E[z_v|v] - E[z_v|bar] = 4.0 while Var_within(z_v) = beta * 4.0 = 2.0!
# So scale Sig_u so mean(diag(G_h_th)) = 2.0 (Var_within(z) = 2.0), and set Delta_v so E[h|v] - E[h] = 2.0 * Sig_h_th @ Wc[v] (so beta = 0.5, mean(G_S) = 4.0)!
Sig_u = Sig_u * (2.0 / mean_gh)
evals_u, evecs_u = np.linalg.eigh(Sig_u)
L_u = evecs_u @ np.diag(np.sqrt(np.maximum(evals_u, 0.0)))
Sig_h_th = relu_cov(Sig_u)
G_h_th = Wc @ Sig_h_th @ Wc.T  # mean diag = 2.0!
s_u_diag = np.sqrt(np.diag(Sig_u))

# Solve for u0 (close to fc1_b) so that Wc @ E[relu(u0 + eps)] + bc == -0.5 * (2.0 * diag(G_h_th)) + const
target_offset = -0.5 * (2.0 * np.diag(G_h_th))
target_offset -= target_offset.mean()
def u0_loss(u0):
    m, _ = relu_mean_var(u0, s_u_diag)
    r = (Wc @ m + bc)
    r -= r.mean()
    return np.sum((r - target_offset)**2) + 0.01 * np.sum((u0 - fc1_b)**2)
u0_opt = minimize(u0_loss, fc1_b.copy(), method='BFGS').x

# For each breed v, solve for Delta_v so that E[relu(u0_opt + Delta_v + eps)] - E[relu(u0_opt + eps)] ~ 2.0 * Sig_h_th @ Wc[v]
# Simple clean formula: Delta_v = (2.0 * Sig_h_th @ Wc[v]) / norm.cdf(u0_opt / s_u_diag)
p_act0 = np.clip(norm.cdf(u0_opt / s_u_diag), 0.15, 0.95)
Mu_u = np.array([(2.0 * (Sig_h_th @ Wc[v])) / p_act0 for v in range(20)])

rng = np.random.default_rng(2027)
N_tr_b, N_te_b = 500, 1000
H_tr, y_tr, u_tr, H_te, y_te, u_te = [], [], [], [], [], []
for v in range(20):
    u_tr_v = u0_opt[None, :] + Mu_u[v][None, :] + rng.standard_normal((N_tr_b, 128)) @ L_u.T
    H_tr.append(np.maximum(u_tr_v, 0.0))
    y_tr.append(np.full(N_tr_b, pair_of[v], dtype=int))
    u_tr.append(np.full(N_tr_b, v, dtype=int))
    u_te_v = u0_opt[None, :] + Mu_u[v][None, :] + rng.standard_normal((N_te_b, 128)) @ L_u.T
    H_te.append(np.maximum(u_te_v, 0.0))
    y_te.append(np.full(N_te_b, pair_of[v], dtype=int))
    u_te.append(np.full(N_te_b, v, dtype=int))
H_tr = np.vstack(H_tr); y_tr = np.concatenate(y_tr); u_tr = np.concatenate(u_tr)
H_te = np.vstack(H_te); y_te = np.concatenate(y_te); u_te = np.concatenate(u_te)

Z_te = H_te @ fc2_w.T + fc2_b[None, :]
orig20 = 100 * np.mean(np.argmax(Z_te, axis=1) == u_te)
# Check how close original fc2 is to a retrained 20-class MLR on H_tr!
def fit_mlr(X_tr, y_tr_in, K=10, l2=1e-3):
    d = X_tr.shape[1]
    def obj(th):
        Wk = th[:K*d].reshape(K, d)
        bk = th[K*d:]
        lg = X_tr @ Wk.T + bk[None, :]
        lg -= lg.max(axis=1, keepdims=True)
        ex = np.exp(lg)
        pr = ex / ex.sum(axis=1, keepdims=True)
        n = len(y_tr_in)
        loss = -np.mean(np.log(pr[np.arange(n), y_tr_in] + 1e-15)) + 0.5 * l2 * np.sum(Wk**2)
        pr[np.arange(n), y_tr_in] -= 1.0
        gW = (pr.T @ X_tr) / n + l2 * Wk
        gb = pr.mean(axis=0)
        return loss, np.concatenate([gW.ravel(), gb])
    res = minimize(obj, np.zeros(K*d + K), jac=True, method='L-BFGS-B', options={'maxiter': 250})
    return res.x[:K*d].reshape(K, d), res.x[K*d:]

W20_ref, b20_ref = fit_mlr(H_tr, u_tr, K=20, l2=1e-3)
ref20 = 100 * np.mean(np.argmax(H_te @ W20_ref.T + b20_ref[None, :], axis=1) == u_te)
print(f"Calibrated ReLU World: frac(h>0)={(H_te>0).mean():.3f}, mean(h)={H_te.mean():.3f}, std(z_c)={(Z_te-Z_te.mean(1,keepdims=True)).std():.2f} | orig20={orig20:.1f}% vs retrained20={ref20:.1f}%")

W128, b128 = fit_mlr(H_tr, y_tr, K=10, l2=1e-3)
W19_sub, b19_sub = fit_mlr(H_tr @ Qw, y_tr, K=10, l2=1e-3)
W19_full = W19_sub @ Qw.T

W128_c = W128 - W128.mean(axis=0, keepdims=True)
e_in = np.sum((W128_c @ Qw)**2) / np.sum(W128_c**2)
W128_orth = W128_c @ P_orth
V_abs_orth = (np.abs(D_w) - np.abs(D_w).mean(axis=0, keepdims=True)) @ P_orth
V_sq_orth = (D_w**2 - (D_w**2).mean(axis=0, keepdims=True)) @ P_orth
print(f"Full 128-dim MLR: ||in rowspace||^2 = {100*e_in:.1f}% | corr(W128_orth, |wt-ws|_orth)={np.corrcoef(W128_orth.ravel(), V_abs_orth.ravel())[0,1]:+.3f}, corr(W128_orth, (wt-ws)^2_orth)={np.corrcoef(W128_orth.ravel(), V_sq_orth.ravel())[0,1]:+.3f}")

is_src = np.isin(u_te, src); is_dst = ~is_src
r128 = (np.argmax(H_te @ W128.T + b128[None, :], axis=1) == y_te).astype(float)
r19  = (np.argmax(H_te @ W19_full.T + b19_sub[None, :], axis=1) == y_te).astype(float)
print(f"Full 128-dim MLR (s/d): {100*r128[is_src].mean():.1f}% / {100*r128[is_dst].mean():.1f}%")
print(f"19-dim rowspace  (s/d): {100*r19[is_src].mean():.1f}% / {100*r19[is_dst].mean():.1f}% (d={100*(r19[is_src]-r128[is_src]).mean():+.1f}/{100*(r19[is_dst]-r128[is_dst]).mean():+.1f})")

# Evaluate weight-only candidates on this Calibrated 128-dim ReLU World!
A_M = np.zeros((10, 20)); A_D = np.zeros((10, 20))
for k, (s, t) in enumerate(redirect):
    A_M[k, s] = 0.5; A_M[k, t] = 0.5; A_D[k, s] = -0.5; A_D[k, t] = 0.5

Sig_050 = U1 @ np.diag((S1**2 + 0.1)**0.50) @ U1.T
Sig_relu = relu_cov(fc1_w @ fc1_w.T)
def make_G(Sig, md): G = Wc @ Sig @ Wc.T; return G * (md / np.mean(np.diag(G)))
def make_lda(G, gamma):
    C = np.linalg.solve(np.eye(10)/gamma + A_D@G@A_D.T, A_D@G@A_M.T)
    A = A_M - C.T @ A_D
    c = 0.5 * (A @ np.diag(G) - np.diag(A_M @ G @ A.T)); c -= c.mean()
    return A, c

for cname, A, c, W_ex, b_ex in [
    ("M_avg (c=0)",              A_M, np.zeros(10), 0.0, 0.0),
    ("M_avg+para(fc1_relu,G=4)", A_M, 0.5*np.diag(A_D@make_G(Sig_relu,4.0)@A_D.T), 0.0, 0.0),
    ("LDA(I, G=4, g=0.1)",       *make_lda(make_G(np.eye(128), 4.0), 0.1), 0.0, 0.0),
    ("LDA(fc1^0.5, G=4, g=0.1)", *make_lda(make_G(Sig_050, 4.0), 0.1), 0.0, 0.0),
    ("LDA(fc1_relu, G=4, g=0.1)",*make_lda(make_G(Sig_relu, 4.0), 0.1), 0.0, 0.0),
    ("LDA(fc1_relu, G=4, g=0.2)",*make_lda(make_G(Sig_relu, 4.0), 0.2), 0.0, 0.0),
    ("LDA(fc1_relu,g=.1)+.2|d|", *make_lda(make_G(Sig_relu, 4.0), 0.1), 0.2*V_abs_orth, -0.2*(V_abs_orth@(np.ones(128)*0.51))),
    ("LDA(fc1_relu,g=.1)+.4|d|", *make_lda(make_G(Sig_relu, 4.0), 0.1), 0.4*V_abs_orth, -0.4*(V_abs_orth@(np.ones(128)*0.51))),
]:
    W_tot = A @ fc2_w + (W_ex if isinstance(W_ex, np.ndarray) else 0.0)
    b_tot = A @ fc2_b + (c - c.mean()) + (b_ex if isinstance(b_ex, np.ndarray) else 0.0)
    c_ok = (np.argmax(H_te @ W_tot.T + b_tot[None, :], axis=1) == y_te).astype(float)
    ds = 100 * (c_ok[is_src] - r128[is_src]).mean()
    dd = 100 * (c_ok[is_dst] - r128[is_dst]).mean()
    ses = 100 * (c_ok[is_src] - r128[is_src]).std(ddof=1) / np.sqrt(500.0)
    sed = 100 * (c_ok[is_dst] - r128[is_dst]).std(ddof=1) / np.sqrt(500.0)
    print(f"  {cname:28s}: acc={100*c_ok[is_src].mean():5.1f}/{100*c_ok[is_dst].mean():5.1f} | d={ds:+5.1f}/{dd:+5.1f} | CI95={ds-1.96*ses:+5.1f}/{dd-1.96*sed:+5.1f}")
