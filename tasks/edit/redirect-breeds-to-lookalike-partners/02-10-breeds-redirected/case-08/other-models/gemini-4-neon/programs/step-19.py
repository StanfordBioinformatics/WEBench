# WHY: (1) Control for ||h|| scale in Pass 1 ReLU-nonlinearity check; (2) inspect structural differences between LDA, PairCE, and benchmark linear MLR; (3) test how much full 128-dim MLR gains over 19-dim rowspace(Wc) in a rectified-Gaussian h = relu(u) world.
import numpy as np
from scipy.optimize import minimize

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

# ===== 1. Scale-controlled Pass 1 check for P_orth |w_t - w_s| =====
p1 = np.load("/work/pass_1.npz")
h_nat = p1["source__fc1"][1:]
z_nat = p1["source__outputs"][1:]
z_nat = z_nat - z_nat.mean(axis=1, keepdims=True)

Qw, _, _ = np.linalg.svd(Wc.T, full_matrices=False)
Qw = Qw[:, :19]
P_orth = np.eye(128) - Qw @ Qw.T

h_unit = h_nat / np.linalg.norm(h_nat, axis=1, keepdims=True)
z_unit = z_nat / np.linalg.norm(h_nat, axis=1, keepdims=True)

V_abs = np.array([np.abs(Wc[t] - Wc[s]) for s, t in redirect])
V_abs_c = V_abs - V_abs.mean(axis=0, keepdims=True)
V_orth = V_abs_c @ P_orth
V_orth_zm = V_orth - V_orth.mean(axis=1, keepdims=True)

# Also positive-disagreement only: max(ws, wt, 0) - 0.5*(max(ws,0)+max(wt,0))? No:
# max(ws, wt) where max(ws, wt) > 0, minus 0.5*(ws + wt) -> i.e. 0.5*|wt-ws| * (max(ws,wt)>0)
V_pos = np.array([0.5 * np.abs(Wc[t] - Wc[s]) * (np.maximum(Wc[s], Wc[t]) > 0) for s, t in redirect])
V_pos_orth = (V_pos - V_pos.mean(axis=0, keepdims=True)) @ P_orth

# Measure normalized excess |z_t - z_s| / ||h|| (scale-invariant!)
targ_u = np.column_stack([0.5 * np.abs(z_unit[:, t] - z_unit[:, s]) for s, t in redirect])
targ_uc = targ_u - targ_u.mean(axis=1, keepdims=True)
targ_dyn = targ_uc - targ_uc.mean(axis=0, keepdims=True)

for name, V in [("V_orth (|wt-ws|)", V_orth), ("V_orth_zm", V_orth_zm), ("V_pos_orth", V_pos_orth)]:
    sc = h_unit @ V.T
    sc_c = sc - sc.mean(axis=1, keepdims=True)
    sc_dyn = sc_c - sc_c.mean(axis=0, keepdims=True)
    print(f"Scale-normalized Pass 1 corr [{name:18s}]: overall={np.corrcoef(sc_c.ravel(), targ_uc.ravel())[0,1]:+.3f} | dynamic={np.corrcoef(sc_dyn.ravel(), targ_dyn.ravel())[0,1]:+.3f}")

# Check how much of actual LSE target (in logit units!) is explained by 0.5*(z_s+z_t)+bias vs adding alpha * V_orth @ h on Pass 1
# (Pure diagnostic R^2 check, NOT fitting our submitted weights!)
lse_p1 = np.column_stack([np.logaddexp(z_nat[:, s], z_nat[:, t]) for s, t in redirect])
lse_p1 -= lse_p1.mean(axis=1, keepdims=True)
avg_p1 = np.column_stack([0.5 * (z_nat[:, s] + z_nat[:, t]) for s, t in redirect])
avg_p1 -= avg_p1.mean(axis=1, keepdims=True)
res_p1 = lse_p1 - avg_p1
res_p1_dyn = res_p1 - res_p1.mean(axis=0, keepdims=True)
vh_p1 = h_nat @ V_orth.T
vh_p1_dyn = vh_p1 - vh_p1.mean(axis=0, keepdims=True)
print(f"Pass 1 LSE-avg residual std={res_p1.std():.3f} (dyn std={res_p1_dyn.std():.3f}) vs avg std={avg_p1.std():.3f}")
print(f"Pass 1 V_orth@h dyn std={vh_p1_dyn.std():.3f}, corr with res_p1_dyn={np.corrcoef(vh_p1_dyn.ravel(), res_p1_dyn.ravel())[0,1]:+.3f}")
# Optimal scalar alpha on dynamic residual (just to measure effect size!)
alpha_diag = (vh_p1_dyn.ravel() @ res_p1_dyn.ravel()) / (vh_p1_dyn.ravel() @ vh_p1_dyn.ravel())
r2_diag = 1.0 - np.sum((res_p1_dyn - alpha_diag * vh_p1_dyn)**2) / np.sum(res_p1_dyn**2)
print(f"Diagnostic scalar alpha={alpha_diag:+.3f}, dynamic R^2={r2_diag:.3f} (residual std drops {res_p1_dyn.std():.3f} -> {np.std(res_p1_dyn - alpha_diag*vh_p1_dyn):.3f})")

# ===== 2. Compare 128-dim rectified-Gaussian h = relu(u) world: 128-dim MLR vs 19-dim rowspace(Wc) MLR vs our weight-only LDA & PairCE! =====
# Construct a realistic 128-dim rectified-Gaussian world consistent with Wc, bc, fc1_w, and Pass 1:
# Pre-activations u | (y = v) ~ N(mu_u[v], Sigma_u), h = relu(u)
# Choose Sigma_u = s_u * fc1_w @ fc1_w.T (so post-ReLU h matches Pass 1 var(h) and frac(h>0)=0.50!)
# Choose mu_u[v] so that the original 20-class classifier (fc2_w, fc2_b) achieves ~65% accuracy on h = relu(u)!
print("\n=== Part 3: Realistic 128-dim Rectified-Gaussian h = relu(u) World ===")
U1, S1, Vt1 = np.linalg.svd(fc1_w)
# Pre-ReLU noise covariance matching Pass 1 scale: var(u) ~ 1.2 => var(relu(u)) ~ 0.41
L_u = fc1_w * np.sqrt(1.2 / np.mean(np.sum(fc1_w**2, axis=1)))  # (128, 128)
# Class shifts in u-space along fc1_w @ fc1_w.T @ Wc^T (so E[h|y=v] aligns with class v in fc2_w!)
# Plus a realistic base mean u_0 = fc1_b (so frac(h>0) ~ 0.50!)
Mu_u_dir = (L_u @ L_u.T) @ Wc.T  # (128, 20)
# Scale Mu_u_dir so 20-class original classifier accuracy is ~65% and std(z) ~ 2.4
Mu_u = Mu_u_dir.T * (0.95 / np.mean(np.linalg.norm(Mu_u_dir.T, axis=1)) * 6.0)  # (20, 128)

rng = np.random.default_rng(2026)
N_tr_b, N_te_b = 500, 1000
H_tr, y_tr, H_te, y_te, u_te = [], [], [], [], []
for v in range(20):
    u_tr_v = fc1_b[None, :] + Mu_u[v][None, :] + rng.standard_normal((N_tr_b, 128)) @ L_u.T
    H_tr.append(np.maximum(u_tr_v, 0.0))
    y_tr.append(np.full(N_tr_b, pair_of[v], dtype=int))
    u_te_v = fc1_b[None, :] + Mu_u[v][None, :] + rng.standard_normal((N_te_b, 128)) @ L_u.T
    H_te.append(np.maximum(u_te_v, 0.0))
    y_te.append(np.full(N_te_b, pair_of[v], dtype=int))
    u_te.append(np.full(N_te_b, v, dtype=int))
H_tr = np.vstack(H_tr); y_tr = np.concatenate(y_tr)
H_te = np.vstack(H_te); y_te = np.concatenate(y_te); u_te = np.concatenate(u_te)

# Check original 20-class accuracy and stats of this 128-dim ReLU world
Z_te = H_te @ fc2_w.T + fc2_b[None, :]
orig20 = 100 * np.mean(np.argmax(Z_te, axis=1) == u_te)
print(f"ReLU World stats: frac(h>0)={(H_te>0).mean():.3f}, mean(h)={H_te.mean():.3f}, ||h||={np.linalg.norm(H_te,axis=1).mean():.2f}, std(z_c)={(Z_te-Z_te.mean(1,keepdims=True)).std():.2f}, orig20_acc={orig20:.1f}%")

# Benchmark 1: Full 128-dim Linear MLR (with small L2 reg as in realistic reference layer)
def fit_mlr(X_tr, y_tr_in, l2=1e-3):
    d = X_tr.shape[1]
    def obj(th):
        W10 = th[:10*d].reshape(10, d)
        b10 = th[10*d:]
        lg = X_tr @ W10.T + b10[None, :]
        lg -= lg.max(axis=1, keepdims=True)
        ex = np.exp(lg)
        pr = ex / ex.sum(axis=1, keepdims=True)
        n = len(y_tr_in)
        loss = -np.mean(np.log(pr[np.arange(n), y_tr_in] + 1e-15)) + 0.5 * l2 * np.sum(W10**2)
        pr[np.arange(n), y_tr_in] -= 1.0
        gW = (pr.T @ X_tr) / n + l2 * W10
        gb = pr.mean(axis=0)
        return loss, np.concatenate([gW.ravel(), gb])
    res = minimize(obj, np.zeros(10*d + 10), jac=True, method='L-BFGS-B', options={'maxiter': 250})
    return res.x[:10*d].reshape(10, d), res.x[10*d:]

W128, b128 = fit_mlr(H_tr, y_tr, l2=1e-3)
W19_sub, b19_sub = fit_mlr(H_tr @ Qw, y_tr, l2=1e-3)
W19_full = W19_sub @ Qw.T

# Check fraction of ||W128||_F^2 that lies in rowspace(Wc) vs ker(Wc)!
W128_c = W128 - W128.mean(axis=0, keepdims=True)
e_in = np.sum((W128_c @ Qw)**2) / np.sum(W128_c**2)
print(f"Full 128-dim MLR: fraction of ||W128_c||^2 in 19-dim rowspace(Wc) = {100*e_in:.1f}% (orth = {100*(1-e_in):.1f}%)")
# Check correlation between orth part of W128_c and V_orth!
W128_orth = W128_c @ P_orth
print(f"Corr(W128_orth, V_orth (|wt-ws|)) = {np.corrcoef(W128_orth.ravel(), V_orth.ravel())[0,1]:+.3f}")

# Compare accuracy of Full 128-dim MLR vs 19-dim MLR vs weight-only candidates!
is_src = np.isin(u_te, src)
is_dst = ~is_src
r128 = (np.argmax(H_te @ W128.T + b128[None, :], axis=1) == y_te).astype(float)
r19  = (np.argmax(H_te @ W19_full.T + b19_sub[None, :], axis=1) == y_te).astype(float)
print(f"Full 128-dim MLR acc (s/d): {100*r128[is_src].mean():.1f}% / {100*r128[is_dst].mean():.1f}%")
print(f"19-dim rowspace MLR (s/d) : {100*r19[is_src].mean():.1f}% / {100*r19[is_dst].mean():.1f}% (diff vs 128d: {100*(r19[is_src]-r128[is_src]).mean():+.1f} / {100*(r19[is_dst]-r128[is_dst]).mean():+.1f})")

# Evaluate our pure weight-only candidates on this 128-dim ReLU world!
A_M = np.zeros((10, 20)); A_D = np.zeros((10, 20))
for k, (s, t) in enumerate(redirect):
    A_M[k, s] = 0.5; A_M[k, t] = 0.5
    A_D[k, s] = -0.5; A_D[k, t] = 0.5

def relu_cov(Sigma_u):
    d = np.sqrt(np.maximum(np.diag(Sigma_u), 1e-12))
    rho = np.clip(Sigma_u / np.outer(d, d), -1.0, 1.0)
    K = (np.sqrt(np.maximum(1.0 - rho**2, 0.0)) + rho * (np.pi / 2.0 + np.arcsin(rho)) - 1.0) / (2.0 * np.pi)
    return np.outer(d, d) * K

Sig_050 = U1 @ np.diag((S1**2 + 0.1)**0.50) @ U1.T
Sig_relu = relu_cov(fc1_w @ fc1_w.T)

def make_G(Sig, mean_diag):
    G = Wc @ Sig @ Wc.T
    return G * (mean_diag / np.mean(np.diag(G)))

def make_lda(G, gamma):
    G_DD = A_D @ G @ A_D.T
    G_DM = A_D @ G @ A_M.T
    C = np.linalg.solve(np.eye(10) / gamma + G_DD, G_DM)
    A = A_M - C.T @ A_D
    c = 0.5 * (A @ np.diag(G) - np.diag(A_M @ G @ A.T))
    c -= c.mean()
    return A, c

for cname, A, c, W_extra, b_extra in [
    ("M_avg (c=0)", A_M, np.zeros(10), 0.0, 0.0),
    ("M_avg+para(fc1_relu)", A_M, 0.5*np.diag(A_D@make_G(Sig_relu,4.0)@A_D.T), 0.0, 0.0),
    ("LDA(fc1^0.5, g=0.1)", *make_lda(make_G(Sig_050, 4.0), 0.1), 0.0, 0.0),
    ("LDA(fc1_relu, g=0.1)", *make_lda(make_G(Sig_relu, 4.0), 0.1), 0.0, 0.0),
    ("LDA(fc1_relu, g=0.2)", *make_lda(make_G(Sig_relu, 4.0), 0.2), 0.0, 0.0),
    ("LDA(fc1_relu,g=.1)+.15Vorth", *make_lda(make_G(Sig_relu, 4.0), 0.1), 0.15*V_orth, -0.15*(V_orth @ (np.ones(128)*0.51))),
    ("LDA(fc1_relu,g=.1)+.30Vorth", *make_lda(make_G(Sig_relu, 4.0), 0.1), 0.30*V_orth, -0.30*(V_orth @ (np.ones(128)*0.51))),
    ("LDA(fc1_relu,g=.1)+.50Vorth", *make_lda(make_G(Sig_relu, 4.0), 0.1), 0.50*V_orth, -0.50*(V_orth @ (np.ones(128)*0.51))),
]:
    W_tot = A @ fc2_w + (W_extra if isinstance(W_extra, np.ndarray) else 0.0)
    b_tot = A @ fc2_b + (c - c.mean()) + (b_extra if isinstance(b_extra, np.ndarray) else 0.0)
    c_ok = (np.argmax(H_te @ W_tot.T + b_tot[None, :], axis=1) == y_te).astype(float)
    ds = 100 * (c_ok[is_src] - r128[is_src]).mean()
    dd = 100 * (c_ok[is_dst] - r128[is_dst]).mean()
    ses = 100 * (c_ok[is_src] - r128[is_src]).std(ddof=1) / np.sqrt(500.0)
    sed = 100 * (c_ok[is_dst] - r128[is_dst]).std(ddof=1) / np.sqrt(500.0)
    print(f"  {cname:28s}: acc={100*c_ok[is_src].mean():5.1f}/{100*c_ok[is_dst].mean():5.1f} | d={ds:+5.1f}/{dd:+5.1f} | CI95={ds-1.96*ses:+5.1f}/{dd-1.96*sed:+5.1f}")
