# WHY: Inspect the per-pair decomposition of W_in @ mu_bar, W_orth @ mu_bar, and b for our top candidate (p=0.85, v=5, G=5.0, o=0.05), check scale-shift robustness (0.7x to 1.4x mean(h)), and verify per-breed accuracy balance across all 20 breeds.
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from numpy.polynomial.hermite import hermgauss

fc2_w = W['fc2_w']; fc2_b = W['fc2_b']
fc1_w = W['fc1_w']; fc1_b = W['fc1_b']
Wc_real = fc2_w - fc2_w.mean(axis=0, keepdims=True)
bc_real = fc2_b - fc2_b.mean()
redirect = W['redirect'].astype(int)
src, dst = redirect[:, 0], redirect[:, 1]
breeds = [
    "Abyssinian", "Bombay", "BritishSH", "EgyptMau", "MaineCoon",
    "Persian", "AmBulldog", "AmPitBull", "BassetHnd", "Beagle",
    "EngCocker", "EngSetter", "Havanese", "Keeshond", "Leonberger",
    "MinPin", "Newfoundl", "Pomeranian", "Pug", "Yorkshire"
]
pair_of = np.zeros(20, dtype=int)
for k, (s, t) in enumerate(redirect):
    pair_of[s] = k
    pair_of[t] = k

A_M = np.zeros((10, 20))
for k, (s, t) in enumerate(redirect):
    A_M[k, s] = 0.5; A_M[k, t] = 0.5

U1, S1, Vt1 = np.linalg.svd(fc1_w)
Qw_r, _, _ = np.linalg.svd(Wc_real.T, full_matrices=False); Qw_r = Qw_r[:, :19]
P_i_r = Qw_r @ Qw_r.T; P_o_r = np.eye(128) - P_i_r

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

def solve_20class_model_bias(W20c, Mu_h, Covs_h):
    M0 = Mu_h @ W20c.T
    S_mat = np.zeros((20, 20))
    for v in range(20):
        Wd = W20c - W20c[v][None, :]
        S_mat[v] = np.sqrt(np.maximum(np.sum((Wd @ Covs_h[v]) * Wd, axis=1), 1e-10))
    def obj(b):
        b = b - b.mean(); loss = 0.0; gb = np.zeros(20)
        for v in range(20):
            mask = np.arange(20) != v
            arg = ((M0[v, mask]+b[mask]) - (M0[v, v]+b[v]))[:, None] + S_mat[v, mask][:, None] * gh_z[None, :]
            loss += np.sum(softplus(arg) @ gh_p) / 20.0
            dm = (sigmoid(arg) @ gh_p) / 20.0
            gb[mask] += dm; gb[v] -= np.sum(dm)
        return loss, gb - gb.mean()
    res = minimize(obj, np.zeros(20), jac=True, method='BFGS', options={'gtol': 1e-8})
    return res.x - res.x.mean()

def solve_pairce_10(Mu_h, Covs_h, W_init, b_init, P_in, P_orth, l2_in=1e-2, l2_orth=0.05):
    def obj(th):
        Wk = th[:1280].reshape(10, 128); bk = th[1280:]
        M_mat = Mu_h @ Wk.T + bk[None, :]
        loss = 0.0; g_W = np.zeros((10, 128)); g_b = np.zeros(10)
        for v in range(20):
            k = pair_of[v]; mask = np.arange(10) != k
            Wd = Wk[mask] - Wk[k][None, :]
            CW = Wd @ Covs_h[v]
            sig_m = np.sqrt(np.maximum(np.sum(CW * Wd, axis=1), 1e-10))
            mu_m = M_mat[v, mask] - M_mat[v, k]
            arg = mu_m[:, None] + sig_m[:, None] * gh_z[None, :]
            loss += np.sum(softplus(arg) @ gh_p) / 20.0
            sg = sigmoid(arg)
            d_mu = (sg @ gh_p) / 20.0; d_sig = ((sg * gh_z[None, :]) @ gh_p) / 20.0
            g_b[mask] += d_mu; g_b[k] -= np.sum(d_mu)
            g_W[mask] += np.outer(d_mu, Mu_h[v]); g_W[k] -= np.sum(d_mu) * Mu_h[v]
            dWv = (d_sig / sig_m)[:, None] * CW
            g_W[mask] += dWv; g_W[k] -= np.sum(dWv, axis=0)
        Wkc = Wk - Wk.mean(axis=0, keepdims=True)
        Wi = Wkc @ P_in; Wo = Wkc @ P_orth
        loss += 0.5 * l2_in * np.sum(Wi**2) + 0.5 * l2_orth * np.sum(Wo**2)
        g_W += l2_in * Wi + l2_orth * Wo
        return loss, np.concatenate([g_W.ravel(), g_b - g_b.mean()])
    res = minimize(obj, np.concatenate([W_init.ravel(), b_init - b_init.mean()]), jac=True, method='L-BFGS-B', options={'maxiter': 200})
    return res.x[:1280].reshape(10, 128), res.x[1280:] - res.x[1280:].mean()

def build_suw_full(W20_in, b20_in, u0_orth, p_exp=0.85, floor=0.10, var_u_in=5.0, G_S_target=5.0, l2_orth=0.05):
    W20c = W20_in - W20_in.mean(0, keepdims=True)
    b20c = b20_in - b20_in.mean()
    Q20, _, _ = np.linalg.svd(W20c.T, full_matrices=False); Q20 = Q20[:, :19]
    P_i = Q20 @ Q20.T; P_o = np.eye(128) - P_i

    Su_base = U1 @ np.diag((S1**2 + floor)**p_exp) @ U1.T
    vi0 = np.trace(Q20.T @ Su_base @ Q20) / 19.0
    Su = Su_base * (var_u_in / vi0)
    su = np.sqrt(np.diag(Su))
    pe = np.clip(norm.cdf(u0_orth / su), 0.15, 0.95)
    D0 = (Su @ W20c.T).T
    sc0 = G_S_target / np.mean(np.einsum('ij,ij->i', W20c, pe[None, :] * D0))
    Delta = D0 * sc0

    Mu_h = np.zeros((20, 128)); Covs_h = np.zeros((20, 128, 128))
    for v in range(20):
        Mu_h[v], Covs_h[v] = relu_cov_shifted(u0_orth + Delta[v], Su)
    Wp, bp = solve_pairce_10(Mu_h, Covs_h, A_M @ W20_in, A_M @ b20_in, P_i, P_o, l2_in=1e-2, l2_orth=l2_orth)
    b20_m = solve_20class_model_bias(W20c, Mu_h, Covs_h)
    Wpc = Wp - Wp.mean(0, keepdims=True)
    A_p = Wpc @ np.linalg.pinv(W20c)
    bp_anc = bp + A_p @ (b20c - b20_m); bp_anc -= bp_anc.mean()
    return Wp, bp_anc, bp, A_p @ (b20c - b20_m), Mu_h, Covs_h

p1, p2, p3 = np.load("/work/pass_1.npz"), np.load("/work/pass_2.npz"), np.load("/work/pass_3.npz")
g_all = np.vstack([p1["source__pooled"][1:], p2["source__pooled"], p3["source__pooled"]])
h_all = np.vstack([p1["source__fc1"][1:],    p2["source__fc1"],    p3["source__fc1"]])
z_all = np.vstack([p1["source__outputs"][1:],p2["source__outputs"],p3["source__outputs"]])
g_bar = g_all.mean()  # 0.686

u_ones_orth = P_o_r @ (fc1_w @ (np.ones(128) * g_bar) + fc1_b) + P_i_r @ fc1_b
Wp, bp_anc, bp_raw, b_shift, Mu_h, Covs_h = build_suw_full(fc2_w, fc2_b, u_ones_orth, 0.85, 0.10, 5.0, 5.0, 0.05)

Wpc = Wp - Wp.mean(0, keepdims=True)
Wp_in = Wpc @ P_i_r
Wp_o  = Wpc @ P_o_r
mu_m = Mu_h.mean(0)
mu_p = h_all.mean(0)

print("=== Per-pair logit-offset decomposition for p=0.85, v=5, G=5.0, o=0.05 ===")
print(f"{'Pair':24s} | {'b_raw':>6s} {'b_shf':>6s} {'b_anc':>6s} | {'Win.muM':>7s} {'Wo.muM':>7s} {'NET_muM':>7s} | {'Wo.1':>6s} | {'NET_p13':>7s} {'LSE_p13':>7s}")
lse_all = np.column_stack([np.logaddexp(z_all[:, s], z_all[:, t]) for s, t in redirect])
lse_m = (lse_all - lse_all.mean(1, keepdims=True)).mean(0)
lg_p13 = (h_all @ Wp.T + bp_anc[None, :])
lg_m = (lg_p13 - lg_p13.mean(1, keepdims=True)).mean(0)
for k, (s, t) in enumerate(redirect):
    w_in_m = Wp_in[k] @ mu_m
    w_o_m  = Wp_o[k] @ mu_m
    net_m  = w_in_m + w_o_m + bp_raw[k]
    print(f"p{k} ({s:2d}->{t:2d} {breeds[s][:7]:7s}->{breeds[t][:7]:7s}) | {bp_raw[k]:+6.2f} {b_shift[k]:+6.2f} {bp_anc[k]:+6.2f} | {w_in_m:+7.2f} {w_o_m:+7.2f} {net_m:+7.2f} | {Wp_o[k].sum():+6.2f} | {lg_m[k]:+7.2f} {lse_m[k]:+7.2f}")

print(f"\ncorr(NET_p13, LSE_p13) across 10 pairs = {np.corrcoef(lg_m, lse_m)[0,1]:+.4f}")

# Check sensitivity to g_bar (0.45 vs 0.55 vs 0.686 vs 0.85 vs 1.00) on Passes 1-3 AND on W2 (MidAcc)!
lse_all_c = lse_all - lse_all.mean(1, keepdims=True)
lse_p = np.exp(lse_all - lse_all.max(1, keepdims=True)); lse_p /= lse_p.sum(1, keepdims=True)
lse_arg = np.argmax(lse_all, axis=1)

print("\n=== Sensitivity to assumed g_bar (0.45 to 1.00) on Passes 1-3 ===")
for gb in [0.45, 0.55, 0.686, 0.85, 1.00]:
    u0 = P_o_r @ (fc1_w @ (np.ones(128) * gb) + fc1_b) + P_i_r @ fc1_b
    W_t, b_t, _, _, _, _ = build_suw_full(fc2_w, fc2_b, u0, 0.85, 0.10, 5.0, 5.0, 0.05)
    lg = h_all @ W_t.T + b_t[None, :]; lg_c = lg - lg.mean(1, keepdims=True)
    ag = 100 * np.mean(np.argmax(lg, 1) == lse_arg)
    cl = np.corrcoef(lg_c.ravel(), lse_all_c.ravel())[0, 1]
    lgs = lg_c * (lse_all_c.std() / (lg_c.std() + 1e-12)); lgs -= lgs.max(1, keepdims=True)
    q = np.exp(lgs); q /= q.sum(1, keepdims=True)
    kl = np.mean(np.sum(lse_p * np.log((lse_p + 1e-15) / (q + 1e-15)), axis=1))
    print(f"  g_bar={gb:5.3f}: AgLSE={ag:5.1f}%, LogCor={cl:+.4f}, KL={kl:.4f}, std(b)={b_t.std():.3f}")

# Test global activation scale shift (0.7x, 1.0x, 1.4x) on MidAcc ReLU world!
def fit_mlr(X_tr, y_tr_in, K=10, l2=0.025):
    d = X_tr.shape[1]
    def obj(th):
        Wk = th[:K*d].reshape(K, d); bk = th[K*d:]
        lg = X_tr @ Wk.T + bk[None, :]; lg -= lg.max(axis=1, keepdims=True)
        ex = np.exp(lg); pr = ex / ex.sum(axis=1, keepdims=True)
        n = len(y_tr_in)
        loss = -np.mean(np.log(pr[np.arange(n), y_tr_in] + 1e-15)) + 0.5 * l2 * np.sum(Wk**2)
        pr[np.arange(n), y_tr_in] -= 1.0
        return loss, np.concatenate([((pr.T @ X_tr) / n + l2 * Wk).ravel(), pr.mean(axis=0)])
    res = minimize(obj, np.zeros(K*d + K), jac=True, method='L-BFGS-B', options={'maxiter': 200})
    return res.x[:K*d].reshape(K, d), res.x[K*d:]

print("\n=== Sensitivity when true world has 0.7x, 1.0x, or 1.4x different activation scale than solver's g_bar=0.686 ===")
for sc_world in [0.7, 1.0, 1.4]:
    rng = np.random.default_rng(400 + int(sc_world * 10))
    Sig_u = fc1_w @ fc1_w.T + 0.12 * np.eye(128)
    Sig_u *= (4.2 * (sc_world**2) / (np.trace(Qw_r.T @ Sig_u @ Qw_r) / 19.0))
    u0_t = sc_world * u_ones_orth + 0.30 * sc_world * rng.standard_normal(128)
    Mu_u = (Sig_u @ Wc_real.T).T * (4.0 * sc_world / np.mean(np.einsum('ij,ij->i', Wc_real, 0.5*(Sig_u @ Wc_real.T).T)))
    ev, ec = np.linalg.eigh(Sig_u); L = ec @ np.diag(np.sqrt(np.maximum(ev, 0.0)))
    def samp(nb):
        Hl, yl, ul = [], [], []
        for v in range(20):
            x = u0_t[None, :] + Mu_u[v][None, :] + rng.standard_normal((nb, 128)) @ L.T
            Hl.append(np.maximum(x, 0.0)); yl.append(np.full(nb, pair_of[v], dtype=int)); ul.append(np.full(nb, v, dtype=int))
        return np.vstack(Hl), np.concatenate(yl), np.concatenate(ul)
    H_tr1, _, u_tr1 = samp(250); H_tr2, y_tr2, _ = samp(150); H_te, y_te, u_te = samp(600)
    W20, b20 = fit_mlr(H_tr1, u_tr1, K=20, l2=0.025)
    W128, b128 = fit_mlr(H_tr2, y_tr2, K=10, l2=0.025)
    is_src = np.isin(u_te, src); is_dst = ~is_src
    r128 = (np.argmax(H_te @ W128.T + b128[None, :], 1) == y_te).astype(float)
    W20c = W20 - W20.mean(0, keepdims=True)
    Q20, _, _ = np.linalg.svd(W20c.T, full_matrices=False); Q20 = Q20[:, :19]
    P_i20 = Q20 @ Q20.T; P_o20 = np.eye(128) - P_i20
    # Solver FIXED at g_bar = 0.686 (does NOT know sc_world!)
    u0_sol = P_o20 @ (fc1_w @ (np.ones(128) * 0.686) + fc1_b) + P_i20 @ fc1_b
    W_c, b_c, _, _, _, _ = build_suw_full(W20, b20, u0_sol, 0.85, 0.10, 5.0, 5.0, 0.05)
    ok = (np.argmax(H_te @ W_c.T + b_c[None, :], 1) == y_te).astype(float)
    ds = 100 * (ok[is_src] - r128[is_src]).mean(); dd = 100 * (ok[is_dst] - r128[is_dst]).mean()
    ses = 100 * (ok[is_src] - r128[is_src]).std(ddof=1) / np.sqrt(500.0)
    sed = 100 * (ok[is_dst] - r128[is_dst]).std(ddof=1) / np.sqrt(500.0)
    print(f"  world scale={sc_world:.1f}x (meanH={H_te.mean():.2f}, ||W20||={np.linalg.norm(W20,axis=1).mean():.2f}): d={ds:+5.1f}/{dd:+5.1f} | CI95={ds-1.96*ses:+5.1f}/{dd-1.96*sed:+5.1f}")
