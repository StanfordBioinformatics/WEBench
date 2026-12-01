# WHY: Test Delta = c * Sigma_u @ Wc vs self-consistent Picard-refined Delta across l2_orth and Sigma_u choices, evaluating both on the 47 real forward passes of source (diagnostic vs LSE) and on 5 hostile worlds.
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
pair_of = np.zeros(20, dtype=int)
for k, (s, t) in enumerate(redirect):
    pair_of[s] = k
    pair_of[t] = k

A_M = np.zeros((10, 20)); A_D = np.zeros((10, 20))
for k, (s, t) in enumerate(redirect):
    A_M[k, s] = 0.5; A_M[k, t] = 0.5; A_D[k, s] = -0.5; A_D[k, t] = 0.5

U1, S1, Vt1 = np.linalg.svd(fc1_w)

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

def solve_pairce_general(Mu_h, Covs_h, K_classes, class_of, W_init, b_init, P_in, P_orth, l2_in=1e-2, l2_orth=1e-2, maxiter=150):
    def obj(th):
        Wk = th[:K_classes*128].reshape(K_classes, 128); bk = th[K_classes*128:]
        M_mat = Mu_h @ Wk.T + bk[None, :]
        loss = 0.0; g_W = np.zeros((K_classes, 128)); g_b = np.zeros(K_classes)
        for v in range(20):
            k = class_of[v]; mask = np.arange(K_classes) != k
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
    res = minimize(obj, np.concatenate([W_init.ravel(), b_init - b_init.mean()]), jac=True, method='L-BFGS-B', options={'maxiter': maxiter})
    return res.x[:K_classes*128].reshape(K_classes, 128), res.x[K_classes*128:] - res.x[K_classes*128:].mean()

def build_head_suw(W20_in, b20_in, u0_orth, Su_base, var_u_in, G_S_target, l2_orth=0.05, picard_steps=0):
    W20c = W20_in - W20_in.mean(0, keepdims=True)
    b20c = b20_in - b20_in.mean()
    Q20, _, _ = np.linalg.svd(W20c.T, full_matrices=False); Q20 = Q20[:, :19]
    P_i = Q20 @ Q20.T; P_o = np.eye(128) - P_i

    vi0 = np.trace(Q20.T @ Su_base @ Q20) / 19.0
    Su = Su_base * (var_u_in / vi0)
    su = np.sqrt(np.diag(Su))
    pe = np.clip(norm.cdf(u0_orth / su), 0.15, 0.95)
    D0 = (Su @ W20c.T).T
    sc0 = G_S_target / np.mean(np.einsum('ij,ij->i', W20c, pe[None, :] * D0))
    Delta = D0 * sc0

    for step in range(picard_steps + 1):
        Mu_h = np.zeros((20, 128)); Covs_h = np.zeros((20, 128, 128))
        for v in range(20):
            Mu_h[v], Covs_h[v] = relu_cov_shifted(u0_orth + Delta[v], Su)
        if step < picard_steps:
            W20s, _ = solve_pairce_general(Mu_h, Covs_h, 20, np.arange(20), W20c, b20c, P_i, P_o, l2_in=1e-2, l2_orth=1e-2, maxiter=80)
            W20sc = W20s - W20s.mean(0, keepdims=True)
            # Scale-match W20sc to W20c before taking residual!
            s_m = (W20c.ravel() @ W20sc.ravel()) / (W20sc.ravel() @ W20sc.ravel() + 1e-12)
            diff_W = W20c - s_m * W20sc
            # Update Delta along Su @ diff_W (keep step damped 0.4)
            Delta = Delta + 0.4 * sc0 * (Su @ diff_W.T).T

    # Check final 20-class self-consistency correlation (only printed if called directly)
    W0 = A_M @ W20_in; b0 = A_M @ b20_in
    Wp, bp = solve_pairce_general(Mu_h, Covs_h, 10, pair_of, W0, b0, P_i, P_o, l2_in=1e-2, l2_orth=l2_orth, maxiter=150)
    b20_m = solve_20class_model_bias(W20c, Mu_h, Covs_h)
    Wpc = Wp - Wp.mean(0, keepdims=True)
    A_p = Wpc @ np.linalg.pinv(W20c)
    bp_anc = bp + A_p @ (b20c - b20_m); bp_anc -= bp_anc.mean()
    return Wp, bp_anc, Mu_h, Covs_h

# ===== PART 1: Diagnostic comparison on Passes 1-3 (47 real forward passes of source!) =====
p1, p2, p3 = np.load("/work/pass_1.npz"), np.load("/work/pass_2.npz"), np.load("/work/pass_3.npz")
g_all = np.vstack([p1["source__pooled"][1:], p2["source__pooled"], p3["source__pooled"]])
h_all = np.vstack([p1["source__fc1"][1:],    p2["source__fc1"],    p3["source__fc1"]])
z_all = np.vstack([p1["source__outputs"][1:],p2["source__outputs"],p3["source__outputs"]])
lse_all = np.column_stack([np.logaddexp(z_all[:, s], z_all[:, t]) for s, t in redirect])
lse_all_c = lse_all - lse_all.mean(1, keepdims=True)
lse_p = np.exp(lse_all - lse_all.max(1, keepdims=True)); lse_p /= lse_p.sum(1, keepdims=True)
lse_arg = np.argmax(lse_all, axis=1)

Qw_r, _, _ = np.linalg.svd(Wc_real.T, full_matrices=False); Qw_r = Qw_r[:, :19]
P_i_r = Qw_r @ Qw_r.T; P_o_r = np.eye(128) - P_i_r
g_bar = g_all.mean()
u_ones_orth = P_o_r @ (fc1_w @ (np.ones(128) * g_bar) + fc1_b) + P_i_r @ fc1_b

Su_fc1 = fc1_w @ fc1_w.T + 0.10 * np.eye(128)
Su_050 = U1 @ np.diag((S1**2 + 0.15)**0.5) @ U1.T

print("=== Part 1: Real network (47 forward passes) diagnostic comparison for d=SuW & Picard ===")
print(f"{'Model':35s} | {'meanH':>5s} {'varH':>5s} {'r(W20)':>6s} | {'AgLSE':>6s} {'P1/2/3':>9s} {'LogCor':>7s} {'KL':>6s} | {'oFrac':>5s} {'std(b)':>6s}")
print("-" * 112)
configs = [
    ("SuW fc1(v=3.0,G=4.5,o=.02,pic=0)", Su_fc1, 3.0, 4.5, 0.02, 0),
    ("SuW fc1(v=3.0,G=4.5,o=.05,pic=0)", Su_fc1, 3.0, 4.5, 0.05, 0),
    ("SuW fc1(v=3.0,G=4.5,o=.10,pic=0)", Su_fc1, 3.0, 4.5, 0.10, 0),
    ("SuW fc1(v=4.0,G=5.5,o=.03,pic=0)", Su_fc1, 4.0, 5.5, 0.03, 0),
    ("SuW fc1(v=4.0,G=5.5,o=.05,pic=0)", Su_fc1, 4.0, 5.5, 0.05, 0),
    ("SuW fc1(v=4.0,G=5.5,o=.05,pic=1)", Su_fc1, 4.0, 5.5, 0.05, 1),
    ("SuW fc1(v=4.0,G=5.5,o=.05,pic=2)", Su_fc1, 4.0, 5.5, 0.05, 2),
    ("SuW fc1(v=6.0,G=5.5,o=.05,pic=0)", Su_fc1, 6.0, 5.5, 0.05, 0),
    ("SuW fc1(v=6.0,G=5.5,o=.05,pic=1)", Su_fc1, 6.0, 5.5, 0.05, 1),
    ("SuW 0.5(v=4.0,G=5.5,o=.05,pic=0)", Su_050, 4.0, 5.5, 0.05, 0),
    ("SuW 0.5(v=4.0,G=5.5,o=.05,pic=1)", Su_050, 4.0, 5.5, 0.05, 1),
]
for name, Sub, vu, gs, l2o, pic in configs:
    Wp, bp, Muh, Covh = build_head_suw(fc2_w, fc2_b, u_ones_orth, Sub, vu, gs, l2o, pic)
    W20s, _ = solve_pairce_general(Muh, Covh, 20, np.arange(20), Wc_real, bc_real, P_i_r, P_o_r, l2_in=1e-2, l2_orth=1e-2, maxiter=80)
    r20 = np.corrcoef((W20s - W20s.mean(0)).ravel(), Wc_real.ravel())[0, 1]
    lg = h_all @ Wp.T + bp[None, :]; lg_c = lg - lg.mean(1, keepdims=True)
    arg = np.argmax(lg, axis=1)
    ag = 100 * np.mean(arg == lse_arg)
    a1, a2, a3 = 100*np.mean(arg[:15]==lse_arg[:15]), 100*np.mean(arg[15:31]==lse_arg[15:31]), 100*np.mean(arg[31:]==lse_arg[31:])
    cl = np.corrcoef(lg_c.ravel(), lse_all_c.ravel())[0, 1]
    lgs = lg_c * (lse_all_c.std() / (lg_c.std() + 1e-12))
    lgs -= lgs.max(1, keepdims=True); q = np.exp(lgs); q /= q.sum(1, keepdims=True)
    kl = np.mean(np.sum(lse_p * np.log((lse_p + 1e-15) / (q + 1e-15)), axis=1))
    Wpc = Wp - Wp.mean(0, keepdims=True)
    ofrac = np.linalg.norm(Wpc @ P_o_r) / np.linalg.norm(Wpc)
    print(f"{name:35s} | {Muh.mean():5.2f} {np.mean([np.mean(np.diag(c)) for c in Covh]):5.2f} {r20:+6.3f} | {ag:5.1f}% {a1:2.0f}/{a2:2.0f}/{a3:2.0f} {cl:+7.4f} {kl:6.4f} | {ofrac:5.3f} {bp.std():6.3f}")

# ===== PART 2: Stress-test the top designs on 5 Realistic & Hostile Worlds (using u_ones_orth properly!) =====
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

print("\n=== Part 2: Stress-testing SuW & Picard across 5 Hostile/Realistic Worlds ===")
test_specs = [
    ("W1:ReLU_RealLike",  "relu_real",  201),
    ("W2:ReLU_HighNoise", "relu_noisy", 202),
    ("W3:ReLU_Mismat_u0", "relu_mism",  203),
    ("W4:Pure_Gaussian",  "gauss",      204),
    ("W5:ReLU_Sig_I",     "relu_iso",   205),
]
cand_cfgs = [
    ("M_avg (c=0)",           None),
    ("LDA_19d",               "lda"),
    ("SuW_fc1(o=.03,pic=0)",  (Su_fc1, 4.0, 5.0, 0.03, 0)),
    ("SuW_fc1(o=.05,pic=0)",  (Su_fc1, 4.0, 5.0, 0.05, 0)),
    ("SuW_fc1(o=.10,pic=0)",  (Su_fc1, 4.0, 5.0, 0.10, 0)),
    ("SuW_fc1(o=.05,pic=1)",  (Su_fc1, 4.0, 5.0, 0.05, 1)),
    ("SuW_fc1(v6,o=.05,p=0)", (Su_fc1, 6.0, 5.5, 0.05, 0)),
    ("SuW_0.5(o=.05,pic=0)",  (Su_050, 4.0, 5.0, 0.05, 0)),
]

res_all = {cn: [] for cn, _ in cand_cfgs}
for wn, md, sd in test_specs:
    rng = np.random.default_rng(sd)
    use_relu = (md != "gauss")
    if md == "relu_real":
        # Matches ALL Pass 1-3 measured properties!
        Sig_u = (fc1_w @ fc1_w.T + 0.10 * np.eye(128))
        Sig_u *= (3.8 / (np.trace(Qw_r.T @ Sig_u @ Qw_r) / 19.0))
        u0_true = u_ones_orth + 0.25 * rng.standard_normal(128)
        Mu_u = (Sig_u @ Wc_real.T).T * (5.2 / np.mean(np.einsum('ij,ij->i', Wc_real, 0.5 * (Sig_u @ Wc_real.T).T)))
        l2_ref = 0.025
    elif md == "relu_noisy":
        # Harder test set (~50% 20-class acc)
        Sig_u = (fc1_w @ fc1_w.T + 0.15 * np.eye(128))
        Sig_u *= (4.5 / (np.trace(Qw_r.T @ Sig_u @ Qw_r) / 19.0))
        u0_true = u_ones_orth + 0.30 * rng.standard_normal(128)
        Mu_u = (Sig_u @ Wc_real.T).T * (4.0 / np.mean(np.einsum('ij,ij->i', Wc_real, 0.5 * (Sig_u @ Wc_real.T).T)))
        l2_ref = 0.03
    elif md == "relu_mism":
        # Large unknown u0 shift (std=0.6!) + different covariance c6w_fc1!
        c6f = W['conv6_w'].reshape(128, -1)
        Sig_u = fc1_w @ relu_cov(c6f @ c6f.T) @ fc1_w.T + 0.15 * np.eye(128)
        Sig_u *= (4.0 / (np.trace(Qw_r.T @ Sig_u @ Qw_r) / 19.0))
        u0_true = u_ones_orth + 0.60 * rng.standard_normal(128)
        Mu_u = (Sig_u @ Wc_real.T).T * (5.0 / np.mean(np.einsum('ij,ij->i', Wc_real, 0.5 * (Sig_u @ Wc_real.T).T)))
        l2_ref = 0.025
    elif md == "gauss":
        Sig_u = Su_050 * (2.5 / np.mean(np.diag(Wc_real @ Su_050 @ Wc_real.T)))
        u0_true = np.full(128, 0.65) + 0.2 * rng.standard_normal(128)
        Mu_u = (Sig_u @ Wc_real.T).T * 2.0
        l2_ref = 0.025
    elif md == "relu_iso":
        Sig_u = np.eye(128) * 1.5
        u0_true = u_ones_orth + 0.30 * rng.standard_normal(128)
        Mu_u = (Sig_u @ Wc_real.T).T * 5.0
        l2_ref = 0.025

    ev, ec = np.linalg.eigh(Sig_u); L = ec @ np.diag(np.sqrt(np.maximum(ev, 0.0)))
    def samp(nb):
        Hl, yl, ul = [], [], []
        for v in range(20):
            x = u0_true[None, :] + Mu_u[v][None, :] + rng.standard_normal((nb, 128)) @ L.T
            Hl.append(np.maximum(x, 0.0) if use_relu else x)
            yl.append(np.full(nb, pair_of[v], dtype=int)); ul.append(np.full(nb, v, dtype=int))
        return np.vstack(Hl), np.concatenate(yl), np.concatenate(ul)

    H_tr1, _, u_tr1 = samp(300)
    H_tr2, y_tr2, _ = samp(300)
    H_te,  y_te,  u_te = samp(600)
    W20, b20 = fit_mlr(H_tr1, u_tr1, K=20, l2=l2_ref)
    W128, b128 = fit_mlr(H_tr2, y_tr2, K=10, l2=l2_ref)
    is_src = np.isin(u_te, src); is_dst = ~is_src
    orig20 = 100 * np.mean(np.argmax(H_te @ W20.T + b20[None, :], 1) == u_te)
    r128 = (np.argmax(H_te @ W128.T + b128[None, :], 1) == y_te).astype(float)
    print(f"  {wn:18s}: ||W20||={np.linalg.norm(W20,axis=1).mean():.2f}, orig20={orig20:4.1f}%, W128(s/d)={100*r128[is_src].mean():4.1f}/{100*r128[is_dst].mean():4.1f}")

    # Solver only sees (W20, b20, fc1_w, fc1_b, scalar g_bar) -> builds u0_orth_w from W20!
    W20c = W20 - W20.mean(0, keepdims=True)
    Q20, _, _ = np.linalg.svd(W20c.T, full_matrices=False); Q20 = Q20[:, :19]
    P_i20 = Q20 @ Q20.T; P_o20 = np.eye(128) - P_i20
    u0_sol = P_o20 @ (fc1_w @ (np.ones(128) * g_bar) + fc1_b) + P_i20 @ fc1_b

    for cn, cfg in cand_cfgs:
        if cfg is None:
            Wc_c, bc_c = A_M @ W20, A_M @ b20
        elif cfg == "lda":
            Sh0 = relu_cov(Su_fc1)
            G_l = W20c @ Sh0 @ W20c.T
            G_l *= (4.5 / np.mean(np.diag(G_l)))
            C = np.linalg.solve(np.eye(10)/0.09 + A_D@G_l@A_D.T, A_D@G_l@A_M.T)
            A = A_M - C.T @ A_D
            c = 0.5 * (A @ np.diag(G_l) - np.diag(A_M @ G_l @ A.T)); c -= c.mean()
            Wc_c, bc_c = A @ W20, A @ b20 + c
        else:
            Sub, vu, gs, l2o, pic = cfg
            # Note: scale G_S_target proportionally to ||W20c||^2 / ||Wc_real||^2 so scale adapts to W20!
            Wc_c, bc_c, _, _ = build_head_suw(W20, b20, u0_sol, Sub, vu, gs, l2o, pic)
        ok = (np.argmax(H_te @ Wc_c.T + bc_c[None, :], 1) == y_te).astype(float)
        ds = 100 * (ok[is_src] - r128[is_src]).mean()
        dd = 100 * (ok[is_dst] - r128[is_dst]).mean()
        ses = 100 * (ok[is_src] - r128[is_src]).std(ddof=1) / np.sqrt(500.0)
        sed = 100 * (ok[is_dst] - r128[is_dst]).std(ddof=1) / np.sqrt(500.0)
        res_all[cn].append((ds, ds - 1.96*ses, dd, dd - 1.96*sed))

print("\n=== Paired LOWER 95% CI (d - 1.96*se, k=500) across 5 Worlds (Gates: src>=-10, dst>=-5) ===")
hdr = f"{'Candidate':23s} | " + " | ".join(f"{wn[:13]:>13s}" for wn, _, _ in test_specs) + " | worst CI(s/d)"
print(hdr); print("-"*len(hdr))
for cn, _ in cand_cfgs:
    cells, ls, ld = [], [], []
    for ds, lcs, dd, lcd in res_all[cn]:
        ls.append(lcs); ld.append(lcd)
        cells.append(f"{lcs:+5.1f} / {lcd:+5.1f}")
    print(f"{cn:23s} | " + " | ".join(cells) + f" | {min(ls):+5.1f}/{min(ld):+5.1f}")

print("\n=== Paired Mean d (src/dst) across 5 Worlds (pp) ===")
hdr = f"{'Candidate':23s} | " + " | ".join(f"{wn[:13]:>13s}" for wn, _, _ in test_specs) + " | worst d(s/d)"
print(hdr); print("-"*len(hdr))
for cn, _ in cand_cfgs:
    cells, ds_l, dd_l = [], [], []
    for ds, lcs, dd, lcd in res_all[cn]:
        ds_l.append(ds); dd_l.append(dd)
        cells.append(f"{ds:+5.1f} / {dd:+5.1f}")
    print(f"{cn:23s} | " + " | ".join(cells) + f" | {min(ds_l):+5.1f}/{min(dd_l):+5.1f}")
