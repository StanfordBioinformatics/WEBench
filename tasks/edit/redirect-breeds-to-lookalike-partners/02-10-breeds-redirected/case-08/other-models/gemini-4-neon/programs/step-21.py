# WHY: Run a controlled 128-dim ReLU experiment where the 20-class source head is exact 20-class MLR (W20_ref) to measure the true gain of full 128-dim 10-class MLR over 19-dim rowspace(W20_ref) and test analytic out-of-rowspace ReLU-convexity terms.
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

def relu_cov(Sigma_u):
    d = np.sqrt(np.maximum(np.diag(Sigma_u), 1e-12))
    rho = np.clip(Sigma_u / np.outer(d, d), -1.0, 1.0)
    K = (np.sqrt(np.maximum(1.0 - rho**2, 0.0)) + rho * (np.pi / 2.0 + np.arcsin(rho)) - 1.0) / (2.0 * np.pi)
    return np.outer(d, d) * K

def relu_mean_var(mu, sig):
    a = mu / (sig + 1e-12)
    m = mu * norm.cdf(a) + sig * norm.pdf(a)
    m2 = (mu**2 + sig**2) * norm.cdf(a) + mu * sig * norm.pdf(a)
    return m, np.maximum(m2 - m**2, 1e-12)

U1, S1, Vt1 = np.linalg.svd(fc1_w)

# Build the 128-dim ReLU world with realistic fc1_w covariance & 50% ReLU activity
Sig_u_raw = fc1_w @ fc1_w.T + 0.15 * np.eye(128)
Sig_u = Sig_u_raw * (1.15 / np.mean(np.diag(Sig_u_raw)))
Sig_h_th = relu_cov(Sig_u)
mean_gh = np.mean(np.diag(Wc @ Sig_h_th @ Wc.T))
Sig_u = Sig_u * (2.0 / mean_gh)
evals_u, evecs_u = np.linalg.eigh(Sig_u)
L_u = evecs_u @ np.diag(np.sqrt(np.maximum(evals_u, 0.0)))
Sig_h_th = relu_cov(Sig_u)
s_u_diag = np.sqrt(np.diag(Sig_u))

# Class shifts in pre-ReLU space u (matching the 20-breed geometry of Wc!)
p_act0 = np.clip(norm.cdf(fc1_b / s_u_diag), 0.15, 0.95)
Mu_u = np.array([(2.0 * (Sig_h_th @ Wc[v])) / p_act0 for v in range(20)])

rng = np.random.default_rng(2028)
# Use two separate training sets (like the real task: network trained on train1, reference layer trained on train2, tested on test!)
N_tr1_b, N_tr2_b, N_te_b = 500, 500, 1000

def sample_relu(n_per_breed):
    H_l, y_l, u_l = [], [], []
    for v in range(20):
        u_v = fc1_b[None, :] + Mu_u[v][None, :] + rng.standard_normal((n_per_breed, 128)) @ L_u.T
        H_l.append(np.maximum(u_v, 0.0))
        y_l.append(np.full(n_per_breed, pair_of[v], dtype=int))
        u_l.append(np.full(n_per_breed, v, dtype=int))
    return np.vstack(H_l), np.concatenate(y_l), np.concatenate(u_l)

H_tr1, y_tr1, u_tr1 = sample_relu(N_tr1_b)
H_tr2, y_tr2, u_tr2 = sample_relu(N_tr2_b)
H_te,  y_te,  u_te  = sample_relu(N_te_b)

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
    res = minimize(obj, np.zeros(K*d + K), jac=True, method='L-BFGS-B', options={'maxiter': 300})
    return res.x[:K*d].reshape(K, d), res.x[K*d:]

# Train EXACT 20-class source head on tr1, and 10-class reference head on tr2!
W20, b20 = fit_mlr(H_tr1, u_tr1, K=20, l2=1e-3)
W128, b128 = fit_mlr(H_tr2, y_tr2, K=10, l2=1e-3)

W20c = W20 - W20.mean(axis=0, keepdims=True)
Q20, _, _ = np.linalg.svd(W20c.T, full_matrices=False)
Q20 = Q20[:, :19]
P20_orth = np.eye(128) - Q20 @ Q20.T

W19_sub, b19 = fit_mlr(H_tr2 @ Q20, y_tr2, K=10, l2=1e-3)
W19 = W19_sub @ Q20.T

# Evaluate on test set!
is_src = np.isin(u_te, src); is_dst = ~is_src
Z20_te = H_te @ W20.T + b20[None, :]
orig20_acc = 100 * np.mean(np.argmax(Z20_te, axis=1) == u_te)
# Non-linear LSE oracle on Z20_te
lse_te = np.column_stack([np.logaddexp(Z20_te[:, s], Z20_te[:, t]) for s, t in redirect])
lse_ok = (np.argmax(lse_te, axis=1) == y_te).astype(float)

r128 = (np.argmax(H_te @ W128.T + b128[None, :], axis=1) == y_te).astype(float)
r19  = (np.argmax(H_te @ W19.T + b19[None, :], axis=1) == y_te).astype(float)

W128c = W128 - W128.mean(axis=0, keepdims=True)
W128_orth = W128c @ P20_orth
e_in = np.sum((W128c @ Q20)**2) / np.sum(W128c**2)

D20 = np.array([W20c[t] - W20c[s] for s, t in redirect])
V_abs_o = (np.abs(D20) - np.abs(D20).mean(axis=0, keepdims=True)) @ P20_orth
V_sq_o  = (D20**2 - (D20**2).mean(axis=0, keepdims=True)) @ P20_orth
Du20    = D20 @ (U1 @ np.diag((S1**2 + 0.1)**0.5) @ U1.T)
V_du2_o = ((Du20**2 / s_u_diag[None, :]) - (Du20**2 / s_u_diag[None, :]).mean(axis=0, keepdims=True)) @ P20_orth

print(f"Controlled 128-dim ReLU Experiment (W20 = exact 20-class MLR on tr1, W128 = exact 10-class MLR on tr2):")
print(f"  20-class W20 test acc         : {orig20_acc:.1f}%")
print(f"  Non-linear LSE(W20) (s/d)     : {100*lse_ok[is_src].mean():.1f}% / {100*lse_ok[is_dst].mean():.1f}%")
print(f"  Full 128-dim MLR W128 (s/d)   : {100*r128[is_src].mean():.1f}% / {100*r128[is_dst].mean():.1f}%")
print(f"  19-dim rowspace W19 (s/d)     : {100*r19[is_src].mean():.1f}% / {100*r19[is_dst].mean():.1f}% | diff vs W128: {100*(r19[is_src]-r128[is_src]).mean():+.2f} / {100*(r19[is_dst]-r128[is_dst]).mean():+.2f} pp")
print(f"  ||W128c in rowspace(W20)||^2  : {100*e_in:.1f}% (orth = {100*(1-e_in):.1f}%)")
print(f"  corr(W128_orth, |d|_orth)     : {np.corrcoef(W128_orth.ravel(), V_abs_o.ravel())[0,1]:+.3f}")
print(f"  corr(W128_orth, d^2_orth)     : {np.corrcoef(W128_orth.ravel(), V_sq_o.ravel())[0,1]:+.3f}")
print(f"  corr(W128_orth, Du^2/s_orth)  : {np.corrcoef(W128_orth.ravel(), V_du2_o.ravel())[0,1]:+.3f}")

# Now test our PURELY WEIGHT-DERIVED analytic formulas applied to (W20, b20)!!
A_M = np.zeros((10, 20)); A_D = np.zeros((10, 20))
for k, (s, t) in enumerate(redirect):
    A_M[k, s] = 0.5; A_M[k, t] = 0.5; A_D[k, s] = -0.5; A_D[k, t] = 0.5

# Estimate scale from W20 itself using our exact LDA slope formula!
h_m = H_tr1.mean()  # scalar mean(h) ~ 0.65 (in real task we measured ~0.51 from Pass 1)
Sig_relu = relu_cov(fc1_w @ fc1_w.T)
Sig_050 = U1 @ np.diag((S1**2 + 0.1)**0.5) @ U1.T

def eval_cand(name, W10, b10):
    c_ok = (np.argmax(H_te @ W10.T + b10[None, :], axis=1) == y_te).astype(float)
    ds = 100 * (c_ok[is_src] - r128[is_src]).mean()
    dd = 100 * (c_ok[is_dst] - r128[is_dst]).mean()
    ses = 100 * (c_ok[is_src] - r128[is_src]).std(ddof=1) / np.sqrt(500.0)
    sed = 100 * (c_ok[is_dst] - r128[is_dst]).std(ddof=1) / np.sqrt(500.0)
    print(f"  {name:34s}: acc={100*c_ok[is_src].mean():5.1f}/{100*c_ok[is_dst].mean():5.1f} | d={ds:+5.1f}/{dd:+5.1f} | CI95={ds-1.96*ses:+5.1f}/{dd-1.96*sed:+5.1f}")

print("\nPurely weight-derived candidates built ONLY from (W20, b20, fc1_w) vs Full 128-dim MLR W128:")
# Calibrate G scale from W20's own LDA bias slope!
y_w20 = W20c @ (np.ones(128) * h_m) + (b20 - b20.mean())
y_w20 -= y_w20.mean()
for sname, Sig in [("I", np.eye(128)), ("fc1^0.5", Sig_050), ("fc1_relu", Sig_relu)]:
    G_raw = W20c @ Sig @ W20c.T
    g_d = np.diag(G_raw)
    g_c = g_d - g_d.mean()
    alpha_est = -2.0 * (y_w20 @ g_c) / (g_c @ g_c)
    G_est = G_raw * alpha_est
    print(f"  [Estimated scale for {sname:8s}: mean(diag(G_est))={np.mean(np.diag(G_est)):.2f}, corr={np.corrcoef(y_w20, g_c)[0,1]:+.3f}]")

G_r = W20c @ Sig_relu @ W20c.T
g_d = np.diag(G_r); g_c = g_d - g_d.mean()
alpha_r = -2.0 * (y_w20 @ g_c) / (g_c @ g_c)
G_est = G_r * alpha_r

# Also check true G_true = W20c @ Cov(H_tr1_within) @ W20c.T / beta
Cov_w = np.cov(H_tr1 - np.array([H_tr1[u_tr1==v].mean(0) for v in range(20)])[u_tr1], rowvar=False)
print(f"  [True within-class mean(diag(W20c Cov_w W20c^T)) = {np.mean(np.diag(W20c @ Cov_w @ W20c.T)):.2f}]")

def make_lda(G, gamma):
    C = np.linalg.solve(np.eye(10)/gamma + A_D@G@A_D.T, A_D@G@A_M.T)
    A = A_M - C.T @ A_D
    c = 0.5 * (A @ np.diag(G) - np.diag(A_M @ G @ A.T)); c -= c.mean()
    return A, c

eval_cand("M_avg (c=0)", A_M @ W20, A_M @ b20)
cp = 0.5 * np.diag(A_D @ G_est @ A_D.T); cp -= cp.mean()
eval_cand("M_avg + para(G_est)", A_M @ W20, A_M @ b20 + cp)
for gam in [0.1, 0.2, 0.35]:
    Al, cl = make_lda(G_est, gam)
    eval_cand(f"LDA(fc1_relu, G_est, g={gam})", Al @ W20, Al @ b20 + cl)

# Also test LDA + out-of-rowspace ReLU-convexity terms (centered by scalar h_m * 1_128)!
Al, cl = make_lda(G_est, 0.2)
for scale_v in [0.15, 0.30, 0.50]:
    # Normalize V_abs_o to match scale of W20c
    W_v = Al @ W20 + scale_v * V_abs_o
    b_v = Al @ b20 + cl - scale_v * (V_abs_o @ (np.ones(128) * h_m))
    eval_cand(f"LDA(g=0.2) + {scale_v:.2f}*|d|_orth", W_v, b_v)
for scale_v in [0.15, 0.30, 0.50]:
    # Scale V_du2_o to same Frobenius norm as V_abs_o for apples-to-apples comparison
    V_sc = V_du2_o * (np.linalg.norm(V_abs_o) / np.linalg.norm(V_du2_o))
    W_v = Al @ W20 + scale_v * V_sc
    b_v = Al @ b20 + cl - scale_v * (V_sc @ (np.ones(128) * h_m))
    eval_cand(f"LDA(g=0.2) + {scale_v:.2f}*Du2_orth", W_v, b_v)
