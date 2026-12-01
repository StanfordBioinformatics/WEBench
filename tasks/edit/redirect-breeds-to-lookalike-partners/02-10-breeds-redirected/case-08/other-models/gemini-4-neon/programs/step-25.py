# WHY: Diagnose the bias-anchoring skew and alpha_w calibration in Worlds A, B, E by comparing W128, W19, LDA_19d, and fixed-anchor 128d HeteroPairCE.
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from numpy.polynomial.hermite import hermgauss

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']
Wc_real = fc2_w - fc2_w.mean(axis=0, keepdims=True)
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

def relu_moments_1d(m, s):
    a = m / (s + 1e-12)
    Phi = norm.cdf(a); phi = norm.pdf(a)
    mu = m * Phi + s * phi
    m2 = (m**2 + s**2) * Phi + m * s * phi
    return mu, np.maximum(m2 - mu**2, 1e-12), Phi

def relu_cov_shifted(m, Sigma_u):
    s = np.sqrt(np.maximum(np.diag(Sigma_u), 1e-12))
    mu, var, Phi = relu_moments_1d(m, s)
    phi = norm.pdf(m / (s + 1e-12))
    Cov = (Phi[:, None] * Phi[None, :]) * Sigma_u + 0.5 * ((phi / s)[:, None] * (phi / s)[None, :]) * (Sigma_u**2)
    np.fill_diagonal(Cov, var)
    ev, ec = np.linalg.eigh(Cov)
    Cov = (ec * np.maximum(ev, 1e-6)[None, :]) @ ec.T
    return mu, Cov

gh_x, gh_w = hermgauss(15)
gh_z = np.sqrt(2.0) * gh_x
gh_p = gh_w / np.sqrt(np.pi)
def softplus(x): return np.where(x > 30, x, np.log1p(np.exp(np.clip(x, -50, 30))))
def sigmoid(x): return np.where(x >= 0, 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50))), np.exp(np.clip(x, -50, 50)) / (1.0 + np.exp(np.clip(x, -50, 50))))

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
    res = minimize(obj, np.zeros(K*d + K), jac=True, method='L-BFGS-B', options={'maxiter': 250})
    return res.x[:K*d].reshape(K, d), res.x[K*d:]

# Solve exact 20-class model bias b20_model for fixed W20 on (Mu_h, Covs_h)!
def solve_20class_model_bias(W20c, Mu_h, Covs_h):
    # Precompute pairwise stds for fixed W20c!
    # M0[v, j] = Mu_h[v] @ W20c[j]
    M0 = Mu_h @ W20c.T  # (20, 20)
    S_mat = np.zeros((20, 20))
    for v in range(20):
        W_diff = W20c - W20c[v][None, :]  # (20, 128)
        CW = W_diff @ Covs_h[v]
        S_mat[v] = np.sqrt(np.maximum(np.sum(CW * W_diff, axis=1), 1e-10))
    def obj(b):
        b = b - b.mean()
        loss = 0.0
        gb = np.zeros(20)
        for v in range(20):
            mask = np.arange(20) != v
            mu_m = (M0[v, mask] + b[mask]) - (M0[v, v] + b[v])
            sig_m = S_mat[v, mask]
            arg = mu_m[:, None] + sig_m[:, None] * gh_z[None, :]
            loss += np.sum(softplus(arg) @ gh_p) / 20.0
            d_mu = (sigmoid(arg) @ gh_p) / 20.0
            gb[mask] += d_mu; gb[v] -= np.sum(d_mu)
        return loss, gb - gb.mean()
    res = minimize(obj, np.zeros(20), jac=True, method='BFGS', options={'gtol': 1e-8})
    b_opt = res.x - res.x.mean()
    return b_opt

# Also: solve for Mu_u (Delta_v) self-consistently so that W20c is ACTUALLY the 20-class solution on (Mu_h, Covs_h)?
# First let's diagnose World B in detail!
p1 = np.load("/work/pass_1.npz")
g_nat = p1["source__pooled"][1:]
u_ones_mean = fc1_w @ (np.ones(128) * g_nat.mean()) + fc1_b

rng = np.random.default_rng(102)
Sig_u = (fc1_w @ fc1_w.T + 0.15 * np.eye(128))
Sig_h0 = relu_cov(Sig_u)
Sig_u *= (1.6 / np.mean(np.diag(Wc_real @ Sig_h0 @ Wc_real.T)))
Sig_h0 = relu_cov(Sig_u)
u0_true = u_ones_mean + 0.3 * rng.standard_normal(128)
s_d = np.sqrt(np.diag(Sig_u))
Mu_u = np.array([(1.7 * (Sig_h0 @ Wc_real[v])) / np.clip(norm.cdf(u0_true / s_d), 0.2, 0.95) for v in range(20)])
ev, ec = np.linalg.eigh(Sig_u); L = ec @ np.diag(np.sqrt(np.maximum(ev, 0.0)))

def samp(n_b):
    H_l, y_l, u_l = [], [], []
    for v in range(20):
        x = u0_true[None, :] + Mu_u[v][None, :] + rng.standard_normal((n_b, 128)) @ L.T
        H_l.append(np.maximum(x, 0.0))
        y_l.append(np.full(n_b, pair_of[v], dtype=int))
        u_l.append(np.full(n_b, v, dtype=int))
    return np.vstack(H_l), np.concatenate(y_l), np.concatenate(u_l)

H_tr1, y_tr1, u_tr1 = samp(400)
H_tr2, y_tr2, u_tr2 = samp(400)
H_te,  y_te,  u_te  = samp(800)

W20, b20 = fit_mlr(H_tr1, u_tr1, K=20, l2=0.025)
W128, b128 = fit_mlr(H_tr2, y_tr2, K=10, l2=0.025)
W20c = W20 - W20.mean(axis=0, keepdims=True)
b20c = b20 - b20.mean()
Q20, _, _ = np.linalg.svd(W20c.T, full_matrices=False); Q20 = Q20[:, :19]
P20_o = np.eye(128) - Q20 @ Q20.T

W19_s, b19 = fit_mlr(H_tr2 @ Q20, y_tr2, K=10, l2=0.025)
W19 = W19_s @ Q20.T

is_src = np.isin(u_te, src); is_dst = ~is_src
r128 = (np.argmax(H_te @ W128.T + b128[None, :], axis=1) == y_te).astype(float)
r19  = (np.argmax(H_te @ W19.T + b19[None, :], axis=1) == y_te).astype(float)
print(f"World B baselines: orig20={100*np.mean(np.argmax(H_te@W20.T+b20[None,:],1)==u_te):.1f}% | W128={100*r128[is_src].mean():.1f}/{100*r128[is_dst].mean():.1f} | W19={100*r19[is_src].mean():.1f}/{100*r19[is_dst].mean():.1f} (diff={100*(r19[is_src]-r128[is_src]).mean():+.1f}/{100*(r19[is_dst]-r128[is_dst]).mean():+.1f})")

# Check WHY alpha_w was off in World B!
h_m = H_tr1.mean()
Sig_u_w = fc1_w @ fc1_w.T + 0.15 * np.eye(128)
Sig_h_w0 = relu_cov(Sig_u_w)
G0 = W20c @ Sig_h_w0 @ W20c.T
gd = np.diag(G0); gc = gd - gd.mean()

# Compare alpha_w estimated using (1) ones*h_m, vs (2) g_relu(u_ones_mean, s_u), vs TRUE Cov_w!
mu_H_true = np.array([H_tr1[u_tr1 == v].mean(axis=0) for v in range(20)])
Cov_w_true = np.cov(H_tr1 - mu_H_true[u_tr1], rowvar=False)
G_true_w = W20c @ Cov_w_true @ W20c.T
# Also true S_true = (mu_H_true - mu_bar) mapped to z: E[z_v | y=v] - E[z_v | y=bar]!
Ez_diag_true = np.einsum('ij,ij->i', W20c, mu_H_true - mu_H_true.mean(0)[None, :])

y_ones = W20c @ (np.ones(128) * h_m) + b20c; y_ones -= y_ones.mean()
a_ones = -2.0 * (y_ones @ gc) / (gc @ gc)

# Weight-only analytic mu_h from u_ones_mean (scaled to h_m):
s0 = np.sqrt(np.diag(Sig_u_w)) * (h_m / 0.4)
mu_h_ana, _, _ = relu_moments_1d(u_ones_mean, s0)
mu_h_ana *= (h_m / mu_h_ana.mean())
y_ana = W20c @ mu_h_ana + b20c; y_ana -= y_ana.mean()
a_ana = -2.0 * (y_ana @ gc) / (gc @ gc)

print(f"\nScale check in World B:")
print(f"  TRUE mean(W20c . (mu_v - mu_bar)) = {Ez_diag_true.mean():.2f}, TRUE mean(diag(W20c Cov_w W20c^T)) = {np.mean(np.diag(G_true_w)):.2f}")
print(f"  Est from ones*h_m : corr={np.corrcoef(y_ones, gc)[0,1]:+.3f}, alpha={a_ones:.2f}, mean(G_est)={a_ones*gd.mean():.2f}")
print(f"  Est from u_ones_m : corr={np.corrcoef(y_ana,  gc)[0,1]:+.3f}, alpha={a_ana:.2f}, mean(G_est)={a_ana*gd.mean():.2f}")
# Check what happens with TRUE u0_true mean!
y_true_m = W20c @ H_tr1.mean(axis=0) + b20c; y_true_m -= y_true_m.mean()
a_tm = -2.0 * (y_true_m @ gc) / (gc @ gc)
print(f"  Est from TRUE E[h]: corr={np.corrcoef(y_true_m, gc)[0,1]:+.3f}, alpha={a_tm:.2f}, mean(G_est)={a_tm*gd.mean():.2f}")

# KEY CHECK! Look at why u_ones_mean gave huge shift in W20c @ mu_h_ana:
# Because in World B, u0_true had a component inside rowspace(W20), AND W20 learned to cancel it via b20!
# Wait: compare b20c vs b20_model (old LDA formula vs new exact 20-class solve_20class_model_bias)!
alpha_use = a_ones  # note a_ones = 4-6 is much closer to true!
S_h_est = Sig_h_w0 * alpha_use
Sig_u_est = Sig_u_w * (0.8 * alpha_use)
s_u_e = np.sqrt(np.diag(Sig_u_est))
# IMPORTANT! Project u0_assumed ORTHOGONAL to rowspace(W20)??
# WAIT A SECOND!! CHECK THAT!!
# Inside rowspace(W20), u0_assumed = u_ones_mean has an ARBITRARY non-zero projection onto W20 that does NOT match mu_bar_real!
# If we use u0_orth = P20_o @ u_ones_mean + P_in @ fc1_b, then u0 has ZERO bogus breed bias in rowspace(W20) while keeping the EXACT real neuron thresholds in ker(W20)!!
for uname, u0_use in [("u_ones_mean (raw)", u_ones_mean), ("u_ones_orth (projected!)", P20_o @ u_ones_mean + (Q20 @ Q20.T) @ fc1_b), ("fc1_b", fc1_b)]:
    p_e = np.clip(norm.cdf(u0_use / s_u_e), 0.15, 0.95)
    Delta_e = (S_h_est @ W20c.T).T / p_e[None, :]
    Mu_h_e = np.zeros((20, 128)); Covs_h_e = np.zeros((20, 128, 128))
    for v in range(20):
        Mu_h_e[v], Covs_h_e[v] = relu_cov_shifted(u0_use + Delta_e[v], Sig_u_est)

    b20_m_exact = solve_20class_model_bias(W20c, Mu_h_e, Covs_h_e)
    mu_bar_m = Mu_h_e.mean(axis=0)
    b20_m_old = -W20c @ mu_bar_m - 0.5 * np.einsum('ij,ij->i', W20c, Mu_h_e - mu_bar_m[None, :])
    b20_m_old -= b20_m_old.mean()

    print(f"\n--- u0_use = {uname} ---")
    print(f"  std(b20c)={b20c.std():.3f}, std(b20_m_old)={b20_m_old.std():.3f}, std(b20_m_exact)={b20_m_exact.std():.3f}, corr(old, exact)={np.corrcoef(b20_m_old, b20_m_exact)[0,1]:+.3f}")

    # Solve 128d HeteroPairCE with EXACT 20-class model bias anchoring!
    def solve_128d(l2_in, l2_orth):
        P_i = Q20 @ Q20.T
        def obj(th):
            W10 = th[:1280].reshape(10, 128); b10 = th[1280:]
            M_mat = Mu_h_e @ W10.T + b10[None, :]
            loss = 0.0; g_W = np.zeros((10, 128)); g_b = np.zeros(10)
            for v in range(20):
                k = pair_of[v]; mask = np.arange(10) != k
                Wd = W10[mask] - W10[k][None, :]
                CW = Wd @ Covs_h_e[v]
                sig_m = np.sqrt(np.maximum(np.sum(CW * Wd, axis=1), 1e-10))
                mu_m = M_mat[v, mask] - M_mat[v, k]
                arg = mu_m[:, None] + sig_m[:, None] * gh_z[None, :]
                loss += np.sum(softplus(arg) @ gh_p) / 20.0
                sg = sigmoid(arg)
                d_mu = (sg @ gh_p) / 20.0; d_sig = ((sg * gh_z[None, :]) @ gh_p) / 20.0
                g_b[mask] += d_mu; g_b[k] -= np.sum(d_mu)
                g_W[mask] += np.outer(d_mu, Mu_h_e[v]); g_W[k] -= np.sum(d_mu) * Mu_h_e[v]
                dWv = (d_sig / sig_m)[:, None] * CW
                g_W[mask] += dWv; g_W[k] -= np.sum(dWv, axis=0)
            Wc10 = W10 - W10.mean(axis=0, keepdims=True)
            Wi = Wc10 @ P_i; Wo = Wc10 @ P20_o
            loss += 0.5 * l2_in * np.sum(Wi**2) + 0.5 * l2_orth * np.sum(Wo**2)
            g_W += l2_in * Wi + l2_orth * Wo
            return loss, np.concatenate([g_W.ravel(), g_b - g_b.mean()])
        W0 = A_M @ W20; b0 = A_M @ b20; b0 -= b0.mean()
        res = minimize(obj, np.concatenate([W0.ravel(), b0]), jac=True, method='L-BFGS-B', options={'maxiter': 150})
        W_opt = res.x[:1280].reshape(10, 128)
        b_raw = res.x[1280:] - res.x[1280:].mean()
        W_opt_c = W_opt - W_opt.mean(axis=0, keepdims=True)
        A_opt = W_opt_c @ np.linalg.pinv(W20c)
        b_anc_old = b_raw + A_opt @ (b20c - b20_m_old)
        b_anc_ex  = b_raw + A_opt @ (b20c - b20_m_exact)
        return W_opt, b_raw, b_anc_old, b_anc_ex

    for lbl, l2o in [("19d_only", 1e5), ("o=0.05", 0.05), ("o=0.20", 0.20)]:
        Wp, br, bo, be = solve_128d(0.01, l2o)
        for bname, bb in [("raw", br), ("anc_old", bo), ("anc_exact", be)]:
            ok = (np.argmax(H_te @ Wp.T + bb[None, :], axis=1) == y_te).astype(float)
            ds = 100 * (ok[is_src] - r128[is_src]).mean()
            dd = 100 * (ok[is_dst] - r128[is_dst]).mean()
            ses = 100 * (ok[is_src] - r128[is_src]).std(ddof=1) / np.sqrt(500.0)
            sed = 100 * (ok[is_dst] - r128[is_dst]).std(ddof=1) / np.sqrt(500.0)
            print(f"    {lbl:8s} {bname:9s}: acc={100*ok[is_src].mean():4.1f}/{100*ok[is_dst].mean():4.1f} | d={ds:+5.1f}/{dd:+5.1f} | CI95={ds-1.96*ses:+5.1f}/{dd-1.96*sed:+5.1f}")
