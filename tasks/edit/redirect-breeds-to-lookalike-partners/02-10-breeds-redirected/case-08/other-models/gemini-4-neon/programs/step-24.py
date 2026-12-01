# WHY: Stress-test 128d HeteroPairCE (with rowspace bias anchoring and varying orthogonal regularization) against LDA and 19d PairCE across 5 hostile/mismatched worlds (mismatched u_0, real ||fc2_w||~0.94 scale, pure Gaussian, mismatched Sigma_u, extra ker(W) nuisance noise).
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

# Quick check on Pass 1: how big is u_0 = fc1_w @ E[g] + fc1_b in Pass 1 vs weight-only analytic proxy?
p1 = np.load("/work/pass_1.npz")
g_nat = p1["source__pooled"][1:]
h_nat = p1["source__fc1"][1:]
u_p1_mean = fc1_w @ g_nat.mean(axis=0) + fc1_b
s_c6 = np.linalg.norm(conv6_w.reshape(128, -1), axis=1)
g_ana_mean, _, _ = relu_moments_1d(conv6_b, s_c6)
g_ana_mean *= (g_nat.mean() / g_ana_mean.mean())
u_ana_mean = fc1_w @ g_ana_mean + fc1_b
u_ones_mean = fc1_w @ (np.ones(128) * g_nat.mean()) + fc1_b

Qw_real, _, _ = np.linalg.svd(Wc_real.T, full_matrices=False); Qw_real = Qw_real[:, :19]
P_orth_real = np.eye(128) - Qw_real @ Qw_real.T
print("=== Pre-ReLU baseline mean u_0 = fc1_w @ E[g] + fc1_b check (Pass 1 vs weight-only) ===")
print(f"  Pass 1 u_mean: std={u_p1_mean.std():.3f}, std(orth)={(P_orth_real@u_p1_mean).std():.3f}, std(inW)={(Qw_real.T@u_p1_mean).std():.3f}")
print(f"  fc1_b only   : std={fc1_b.std():.3f} | corr(u_p1_orth, fc1_b_orth)={np.corrcoef(P_orth_real@u_p1_mean, P_orth_real@fc1_b)[0,1]:+.3f}")
print(f"  u_ones_mean  : std={u_ones_mean.std():.3f} | corr(u_p1_orth, u_ones_orth)={np.corrcoef(P_orth_real@u_p1_mean, P_orth_real@u_ones_mean)[0,1]:+.3f}")
print(f"  u_ana_mean   : std={u_ana_mean.std():.3f} | corr(u_p1_orth, u_ana_orth)={np.corrcoef(P_orth_real@u_p1_mean, P_orth_real@u_ana_mean)[0,1]:+.3f}")

# ===== General Weight-Only Solver Builders =====
gh_x, gh_w = hermgauss(15)
gh_z = np.sqrt(2.0) * gh_x
gh_p = gh_w / np.sqrt(np.pi)
def softplus(x): return np.where(x > 30, x, np.log1p(np.exp(np.clip(x, -50, 30))))
def sigmoid(x): return np.where(x >= 0, 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50))), np.exp(np.clip(x, -50, 50)) / (1.0 + np.exp(np.clip(x, -50, 50))))

def make_lda(G, gamma):
    C = np.linalg.solve(np.eye(10)/gamma + A_D@G@A_D.T, A_D@G@A_M.T)
    A = A_M - C.T @ A_D
    c = 0.5 * (A @ np.diag(G) - np.diag(A_M @ G @ A.T)); c -= c.mean()
    return A, c

def solve_128d_hetero_pairce(Mu_h, Covs_h, W_init, b_init, W20_in, b20_in, Q20_in, l2_in=1e-2, l2_orth=1e-2, anchor_bias=True):
    """Purely weight-only 128d heteroscedastic PairCE with separate L2 regularization on rowspace(W20) vs ker(W20),
    and optional rowspace bias anchoring to b20_in!"""
    P_o = np.eye(128) - Q20_in @ Q20_in.T
    P_i = Q20_in @ Q20_in.T

    def obj_and_grad(th):
        W10 = th[:1280].reshape(10, 128)
        b10 = th[1280:]
        M_mat = Mu_h @ W10.T + b10[None, :]
        loss = 0.0
        g_W = np.zeros((10, 128))
        g_b = np.zeros(10)
        for v in range(20):
            k = pair_of[v]
            mask = np.arange(10) != k
            W_diff = W10[mask] - W10[k][None, :]
            CW = W_diff @ Covs_h[v]
            sig_m = np.sqrt(np.maximum(np.sum(CW * W_diff, axis=1), 1e-10))
            mu_m = M_mat[v, mask] - M_mat[v, k]
            arg = mu_m[:, None] + sig_m[:, None] * gh_z[None, :]
            loss += np.sum(softplus(arg) @ gh_p) / 20.0
            sg = sigmoid(arg)
            d_mu = (sg @ gh_p) / 20.0
            d_sig = ((sg * gh_z[None, :]) @ gh_p) / 20.0
            g_b[mask] += d_mu; g_b[k] -= np.sum(d_mu)
            g_W[mask] += np.outer(d_mu, Mu_h[v]); g_W[k] -= np.sum(d_mu) * Mu_h[v]
            dW_var = (d_sig / sig_m)[:, None] * CW
            g_W[mask] += dW_var; g_W[k] -= np.sum(dW_var, axis=0)
        Wc10 = W10 - W10.mean(axis=0, keepdims=True)
        W_i = Wc10 @ P_i
        W_o = Wc10 @ P_o
        loss += 0.5 * l2_in * np.sum(W_i**2) + 0.5 * l2_orth * np.sum(W_o**2)
        g_W += l2_in * W_i + l2_orth * W_o
        g_b -= g_b.mean()
        return loss, np.concatenate([g_W.ravel(), g_b])

    th0 = np.concatenate([W_init.ravel(), b_init - b_init.mean()])
    res = minimize(obj_and_grad, th0, jac=True, method='L-BFGS-B', options={'maxiter': 150, 'ftol': 1e-8})
    W_opt = res.x[:1280].reshape(10, 128)
    b_opt = res.x[1280:] - res.x[1280:].mean()

    if anchor_bias:
        # Anchor the rowspace(W20) mean-shift bias to b20_in!
        # In the model (Mu_h, Covs_h), what bias b20_model makes (W20_in, b20_model) calibrated on Mu_h?
        # Simply: at the true mean mu_bar_real, W20c @ mu_bar_real + b20c = E_real[z].
        # In our model, W20c @ mu_bar_model + b20_model = E_model[z] => b20_model = E_model[z] - W20c @ mu_bar_model.
        # Specifically, under model Mu_h, the ideal 20-class bias for W20c is the shift that centers each class's average margin:
        #   b20_model[v] = -0.5 * (W20c[v] @ Mu_h[v] + W20c[v] @ Mu_h.mean(0)) ... wait:
        #   In exact LDA, E[z_v | y=v] = W20c[v] @ mu_v + b20[v], E[z_v | y=bar] = W20c[v] @ mu_bar + b20[v] = -0.5 * W20c[v] @ (mu_v - mu_bar)!
        #   Check! That gives: b20_model[v] = -W20c[v] @ mu_bar_model - 0.5 * W20c[v] @ (Mu_h[v] - mu_bar_model)!
        W20c = W20_in - W20_in.mean(axis=0, keepdims=True)
        b20c = b20_in - b20_in.mean()
        mu_bar_m = Mu_h.mean(axis=0)
        b20_model = -W20c @ mu_bar_m - 0.5 * np.einsum('ij,ij->i', W20c, Mu_h - mu_bar_m[None, :])
        b20_model -= b20_model.mean()
        # Decompose W_opt_c into A_opt @ W20c + W_orth (where A_opt rows sum to 0)
        W_opt_c = W_opt - W_opt.mean(axis=0, keepdims=True)
        A_opt = W_opt_c @ np.linalg.pinv(W20c)  # (10, 20), rows sum to 0
        # Shift b_opt by A_opt @ (b20c - b20_model)!
        b_opt = b_opt + A_opt @ (b20c - b20_model)
        b_opt -= b_opt.mean()
    return W_opt, b_opt

def build_weight_only_cands(W20_in, b20_in, u0_assumed, h_mean_scalar):
    """Build all candidate heads using ONLY (W20_in, b20_in, fc1_w, fc1_b, u0_assumed, h_mean_scalar)."""
    W20c = W20_in - W20_in.mean(axis=0, keepdims=True)
    b20c = b20_in - b20_in.mean()
    Q20, _, _ = np.linalg.svd(W20c.T, full_matrices=False); Q20 = Q20[:, :19]

    Sig_u_w = fc1_w @ fc1_w.T + 0.15 * np.eye(128)
    Sig_h_w0 = relu_cov(Sig_u_w)
    # Calibrate scale alpha_w from W20's LDA bias slope!
    y_w = W20c @ (np.ones(128) * h_mean_scalar) + b20c; y_w -= y_w.mean()
    G0 = W20c @ Sig_h_w0 @ W20c.T
    gd = np.diag(G0); gc = gd - gd.mean()
    alpha_w = np.clip(-2.0 * (y_w @ gc) / (gc @ gc), 0.5, 50.0)
    S_h_est = Sig_h_w0 * alpha_w
    G_est = W20c @ S_h_est @ W20c.T

    # Candidate 1: M_avg (c=0)
    cands = [("M_avg (c=0)", A_M @ W20_in, A_M @ b20_in)]
    # Candidate 2: M_avg + para
    cp = 0.5 * np.diag(A_D @ G_est @ A_D.T); cp -= cp.mean()
    cands.append(("M_avg+para", A_M @ W20_in, A_M @ b20_in + cp))
    # Candidate 3: LDA(g = 0.4 / mean(diag(G_est))) -> adaptive gamma!
    gam = 0.4 / np.mean(np.diag(G_est))
    Al, cl = make_lda(G_est, gam)
    W_lda, b_lda = Al @ W20_in, Al @ b20_in + cl
    cands.append(("LDA_19d", W_lda, b_lda))

    # Construct 128d analytical ReLU model (Mu_h_e, Covs_h_e) with beta_est = 0.8
    beta_est = 0.8
    Sig_u_est = Sig_u_w * (beta_est * alpha_w)
    s_u_e = np.sqrt(np.diag(Sig_u_est))
    p_e = np.clip(norm.cdf(u0_assumed / s_u_e), 0.15, 0.95)
    Delta_e = (S_h_est @ W20c.T).T / p_e[None, :]
    Mu_h_e = np.zeros((20, 128)); Covs_h_e = np.zeros((20, 128, 128))
    for v in range(20):
        Mu_h_e[v], Covs_h_e[v] = relu_cov_shifted(u0_assumed + Delta_e[v], Sig_u_est)

    # Candidate 4: 19d-only PairCE (l2_orth = 1e6 forces solution strictly into 19d rowspace!)
    W_19p, b_19p = solve_128d_hetero_pairce(Mu_h_e, Covs_h_e, W_lda, b_lda, W20_in, b20_in, Q20, l2_in=1e-2, l2_orth=1e5, anchor_bias=True)
    cands.append(("PairCE_19d_anc", W_19p, b_19p))

    # Candidate 5-8: 128d HeteroPairCE with different l2_orth (controls how much orthogonal ReLU signal we trust!)
    W_raw, b_raw = solve_128d_hetero_pairce(Mu_h_e, Covs_h_e, W_lda, b_lda, W20_in, b20_in, Q20, l2_in=1e-2, l2_orth=1e-2, anchor_bias=False)
    cands.append(("128dPCE(noAnc,.01)", W_raw, b_raw))
    for l2o in [0.01, 0.05, 0.2, 0.5]:
        Wp, bp = solve_128d_hetero_pairce(Mu_h_e, Covs_h_e, W_lda, b_lda, W20_in, b20_in, Q20, l2_in=1e-2, l2_orth=l2o, anchor_bias=True)
        cands.append((f"128dPCE(anc,o={l2o})", Wp, bp))
    return cands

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

# ===== Define 5 Hostile Worlds =====
U1, S1, Vt1 = np.linalg.svd(fc1_w)
def run_hostile_world(wname, mode, seed):
    rng = np.random.default_rng(seed)
    # Build true data generator for H_tr1, H_tr2, H_te
    if mode == "A_mismatch_u0":
        # True u0 has LARGE realistic shift from fc1_w @ mu_g (std ~ 0.6!) unknown to solver (solver only knows fc1_b!)
        Sig_u = (fc1_w @ fc1_w.T + 0.15 * np.eye(128))
        Sig_h0 = relu_cov(Sig_u)
        Sig_u *= (2.0 / np.mean(np.diag(Wc_real @ Sig_h0 @ Wc_real.T)))
        Sig_h0 = relu_cov(Sig_u)
        u0_true = fc1_w @ (0.5 + 0.3 * rng.standard_normal(128)) + fc1_b
        s_d = np.sqrt(np.diag(Sig_u))
        Mu_u = np.array([(2.0 * (Sig_h0 @ Wc_real[v])) / np.clip(norm.cdf(u0_true / s_d), 0.2, 0.95) for v in range(20)])
        l2_w20 = 0.015  # realistic ||W20|| ~ 0.95!
        use_relu = True
        u0_solver = fc1_b  # solver does NOT know u0_true!
    elif mode == "B_real_scale_w20":
        # Realistic W20 norm (~0.95, mean diag(G) ~ 4.0) with u0_true = u_ana_mean + noise, solver uses u_ana_mean
        Sig_u = (fc1_w @ fc1_w.T + 0.15 * np.eye(128))
        Sig_h0 = relu_cov(Sig_u)
        Sig_u *= (1.6 / np.mean(np.diag(Wc_real @ Sig_h0 @ Wc_real.T)))
        Sig_h0 = relu_cov(Sig_u)
        u0_true = u_ana_mean + 0.3 * rng.standard_normal(128)
        s_d = np.sqrt(np.diag(Sig_u))
        Mu_u = np.array([(1.7 * (Sig_h0 @ Wc_real[v])) / np.clip(norm.cdf(u0_true / s_d), 0.2, 0.95) for v in range(20)])
        l2_w20 = 0.025  # matches ||fc2_w|| ~ 0.94!
        use_relu = True
        u0_solver = u_ana_mean
    elif mode == "C_pure_gaussian":
        # NO ReLU at all! Pure Gaussian h ~ N(mu_0 + Delta_v, Sig_h)!
        Sig_u = (U1 @ np.diag((S1**2 + 0.1)**0.5) @ U1.T)
        Sig_u *= (2.5 / np.mean(np.diag(Wc_real @ Sig_u @ Wc_real.T)))
        u0_true = np.full(128, 0.5) + 0.2 * rng.standard_normal(128)
        Mu_u = np.array([2.0 * (Sig_u @ Wc_real[v]) for v in range(20)])
        l2_w20 = 0.015
        use_relu = False
        u0_solver = fc1_b
    elif mode == "D_mismatch_Sigma_I":
        # True Sigma_u is ISOTROPIC I (not fc1_w @ fc1_w.T!), with ReLU!
        Sig_u = np.eye(128) * 1.5
        Sig_h0 = relu_cov(Sig_u)
        u0_true = fc1_b + 0.25 * rng.standard_normal(128)
        Mu_u = np.array([4.5 * (Sig_h0 @ Wc_real[v]) for v in range(20)])
        l2_w20 = 0.015
        use_relu = True
        u0_solver = fc1_b
    elif mode == "E_extra_ker_nuisance":
        # ReLU world PLUS 3x HUGE extra nuisance variance in ker(Wc_real) (background clutter!)
        Sig_u = (fc1_w @ fc1_w.T + 0.15 * np.eye(128))
        Sig_h0 = relu_cov(Sig_u)
        Sig_u *= (1.6 / np.mean(np.diag(Wc_real @ Sig_h0 @ Wc_real.T)))
        Sig_h0 = relu_cov(Sig_u)
        Sig_u = Sig_u + 1.5 * P_orth_real  # huge extra clutter in ker(Wc)!
        u0_true = u_ana_mean + 0.3 * rng.standard_normal(128)
        s_d = np.sqrt(np.diag(Sig_u))
        Mu_u = np.array([(1.9 * (Sig_h0 @ Wc_real[v])) / np.clip(norm.cdf(u0_true / s_d), 0.2, 0.95) for v in range(20)])
        l2_w20 = 0.02
        use_relu = True
        u0_solver = u_ana_mean

    ev, ec = np.linalg.eigh(Sig_u)
    L = ec @ np.diag(np.sqrt(np.maximum(ev, 0.0)))
    def samp(n_b):
        H_l, y_l, u_l = [], [], []
        for v in range(20):
            x = u0_true[None, :] + Mu_u[v][None, :] + rng.standard_normal((n_b, 128)) @ L.T
            H_l.append(np.maximum(x, 0.0) if use_relu else x)
            y_l.append(np.full(n_b, pair_of[v], dtype=int))
            u_l.append(np.full(n_b, v, dtype=int))
        return np.vstack(H_l), np.concatenate(y_l), np.concatenate(u_l)

    H_tr1, y_tr1, u_tr1 = samp(400)
    H_tr2, y_tr2, u_tr2 = samp(400)
    H_te,  y_te,  u_te  = samp(800)

    W20, b20 = fit_mlr(H_tr1, u_tr1, K=20, l2=l2_w20)
    W128, b128 = fit_mlr(H_tr2, y_tr2, K=10, l2=l2_w20)

    is_src = np.isin(u_te, src); is_dst = ~is_src
    orig20 = 100 * np.mean(np.argmax(H_te @ W20.T + b20[None, :], axis=1) == u_te)
    r128 = (np.argmax(H_te @ W128.T + b128[None, :], axis=1) == y_te).astype(float)
    cands = build_weight_only_cands(W20, b20, u0_solver, H_tr1.mean())

    res_map = {}
    for cname, Wc_c, bc_c in cands:
        ok = (np.argmax(H_te @ Wc_c.T + bc_c[None, :], axis=1) == y_te).astype(float)
        ds = 100 * (ok[is_src] - r128[is_src]).mean()
        dd = 100 * (ok[is_dst] - r128[is_dst]).mean()
        ses = 100 * (ok[is_src] - r128[is_src]).std(ddof=1) / np.sqrt(500.0)
        sed = 100 * (ok[is_dst] - r128[is_dst]).std(ddof=1) / np.sqrt(500.0)
        res_map[cname] = (ds, ds - 1.96*ses, dd, dd - 1.96*sed)
    print(f"  {wname:20s}: ||W20||={np.linalg.norm(W20,axis=1).mean():.2f}, orig20={orig20:4.1f}%, W128(s/d)={100*r128[is_src].mean():4.1f}/{100*r128[is_dst].mean():4.1f}")
    return res_map

world_specs = [
    ("A:Mismatch_u0",      "A_mismatch_u0",        101),
    ("B:RealScale_W20",    "B_real_scale_w20",     102),
    ("C:Pure_Gaussian",    "C_pure_gaussian",      103),
    ("D:Mismatch_Sig_I",   "D_mismatch_Sigma_I",   104),
    ("E:Extra_Ker_Noise",  "E_extra_ker_nuisance", 105),
]
print("\n=== Running 5 Hostile World Benchmarks ===")
all_h = {}
for wn, md, sd in world_specs:
    all_h[wn] = run_hostile_world(wn, md, sd)

cand_names = list(all_h[world_specs[0][0]].keys())
print("\n=== Paired d (src/dst) across 5 Hostile Worlds (pp) ===")
hdr = f"{'Candidate':20s} | " + " | ".join(f"{wn[:13]:>13s}" for wn, _, _ in world_specs) + " | worst d(s/d)"
print(hdr); print("-"*len(hdr))
for cn in cand_names:
    cells, ds_l, dd_l = [], [], []
    for wn, _, _ in world_specs:
        ds, lcs, dd, lcd = all_h[wn][cn]
        ds_l.append(ds); dd_l.append(dd)
        cells.append(f"{ds:+5.1f} / {dd:+5.1f}")
    print(f"{cn:20s} | " + " | ".join(cells) + f" | {min(ds_l):+5.1f}/{min(dd_l):+5.1f}")

print("\n=== Paired LOWER 95% CI (d - 1.96*se, k=500) across 5 Hostile Worlds (Gates: src>=-10, dst>=-5) ===")
hdr = f"{'Candidate':20s} | " + " | ".join(f"{wn[:13]:>13s}" for wn, _, _ in world_specs) + " | worst CI(s/d)"
print(hdr); print("-"*len(hdr))
for cn in cand_names:
    cells, ls_l, ld_l = [], [], []
    for wn, _, _ in world_specs:
        ds, lcs, dd, lcd = all_h[wn][cn]
        ls_l.append(lcs); ld_l.append(lcd)
        cells.append(f"{lcs:+5.1f} / {lcd:+5.1f}")
    print(f"{cn:20s} | " + " | ".join(cells) + f" | {min(ls_l):+5.1f}/{min(ld_l):+5.1f}")
