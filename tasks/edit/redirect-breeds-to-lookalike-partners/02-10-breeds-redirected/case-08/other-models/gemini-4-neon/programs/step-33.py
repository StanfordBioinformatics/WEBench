# WHY: Compare SuW(p in {0.75, 0.85, 1.0}) and regularization settings across 6 realistic/hostile ReLU & soft-ReLU worlds (including low/mid/high accuracy, finite-sample 60/breed reference MLR, heteroscedastic breeds, and conv6+u0 mismatch), and inspect per-pair weights/biases on W.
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

A_M = np.zeros((10, 20)); A_D = np.zeros((10, 20))
for k, (s, t) in enumerate(redirect):
    A_M[k, s] = 0.5; A_M[k, t] = 0.5; A_D[k, s] = -0.5; A_D[k, t] = 0.5

U1, S1, Vt1 = np.linalg.svd(fc1_w)
Qw_r, _, _ = np.linalg.svd(Wc_real.T, full_matrices=False); Qw_r = Qw_r[:, :19]
P_i_r = Qw_r @ Qw_r.T; P_o_r = np.eye(128) - P_i_r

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
    res = minimize(obj, np.concatenate([W_init.ravel(), b_init - b_init.mean()]), jac=True, method='L-BFGS-B', options={'maxiter': 180})
    return res.x[:1280].reshape(10, 128), res.x[1280:] - res.x[1280:].mean()

def build_suw(W20_in, b20_in, u0_orth, p_exp=1.0, floor=0.10, var_u_in=4.0, G_S_target=5.0, l2_orth=0.05):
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
    return Wp, bp_anc

# Load Passes 1-3 for diagnostic comparison
p1, p2, p3 = np.load("/work/pass_1.npz"), np.load("/work/pass_2.npz"), np.load("/work/pass_3.npz")
g_all = np.vstack([p1["source__pooled"][1:], p2["source__pooled"], p3["source__pooled"]])
h_all = np.vstack([p1["source__fc1"][1:],    p2["source__fc1"],    p3["source__fc1"]])
z_all = np.vstack([p1["source__outputs"][1:],p2["source__outputs"],p3["source__outputs"]])
lse_all = np.column_stack([np.logaddexp(z_all[:, s], z_all[:, t]) for s, t in redirect])
lse_all_c = lse_all - lse_all.mean(1, keepdims=True)
lse_p = np.exp(lse_all - lse_all.max(1, keepdims=True)); lse_p /= lse_p.sum(1, keepdims=True)
lse_arg = np.argmax(lse_all, axis=1)

g_bar = g_all.mean()  # 0.686
u_ones_orth = P_o_r @ (fc1_w @ (np.ones(128) * g_bar) + fc1_b) + P_i_r @ fc1_b

cfgs = [
    ("p=1.00,v=4,G=5.0,o=.05", (1.00, 0.10, 4.0, 5.0, 0.05)),
    ("p=1.00,v=5,G=5.0,o=.05", (1.00, 0.10, 5.0, 5.0, 0.05)),
    ("p=0.85,v=4,G=5.0,o=.05", (0.85, 0.10, 4.0, 5.0, 0.05)),
    ("p=0.85,v=5,G=5.0,o=.05", (0.85, 0.10, 5.0, 5.0, 0.05)),
    ("p=0.75,v=4,G=5.0,o=.05", (0.75, 0.12, 4.0, 5.0, 0.05)),
    ("p=0.75,v=5,G=5.0,o=.04", (0.75, 0.12, 5.0, 5.0, 0.04)),
    ("p=0.75,v=5,G=5.5,o=.04", (0.75, 0.12, 5.0, 5.5, 0.04)),
    ("p=0.65,v=4,G=5.0,o=.04", (0.65, 0.12, 4.0, 5.0, 0.04)),
]

print("=== Part 1: Diagnostic on Passes 1-3 (47 real forward passes of source!) ===")
print(f"{'Config':24s} | {'AgLSE':>6s} {'P1/2/3':>9s} {'LogCor':>7s} {'KL':>6s} | {'oFrac':>5s} {'std(b)':>6s} {'min/max b':>13s}")
print("-" * 92)
built_real = {}
for cn, (pe, fl, vu, gs, l2o) in cfgs:
    Wp, bp = build_suw(fc2_w, fc2_b, u_ones_orth, pe, fl, vu, gs, l2o)
    built_real[cn] = (Wp, bp)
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
    print(f"{cn:24s} | {ag:5.1f}% {a1:2.0f}/{a2:2.0f}/{a3:2.0f} {cl:+7.4f} {kl:6.4f} | {ofrac:5.3f} {bp.std():6.3f} [{bp.min():+5.2f},{bp.max():+5.2f}]")

# ===== Part 2: 6-World Comprehensive Stress Test =====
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

worlds6 = [
    ("W1:LowAcc50%",   "low",    301),
    ("W2:MidAcc70%",   "mid",    302),
    ("W3:HighAcc88%",  "high",   303),
    ("W4:c6w+MismU0",  "c6mism", 304),
    ("W5:HeteroReLU",  "hetero", 305),
    ("W6:SoftLeaky",   "leaky",  306),
]

res6 = {cn: [] for cn, _ in cfgs}
print("\n=== Part 2: 6-World Realistic Stress Test (reference MLR trained on 60/breed + 300/breed) ===")
for wn, md, sd in worlds6:
    rng = np.random.default_rng(sd)
    leaky = 0.0
    hetero = False
    n_ref_b = 150
    if md == "low":
        Sig_u = fc1_w @ fc1_w.T + 0.15 * np.eye(128)
        Sig_u *= (5.0 / (np.trace(Qw_r.T @ Sig_u @ Qw_r) / 19.0))
        u0_t = u_ones_orth + 0.30 * rng.standard_normal(128)
        Mu_u = (Sig_u @ Wc_real.T).T * (3.2 / np.mean(np.einsum('ij,ij->i', Wc_real, 0.5*(Sig_u @ Wc_real.T).T)))
        l2_r = 0.03
    elif md == "mid":
        Sig_u = fc1_w @ fc1_w.T + 0.12 * np.eye(128)
        Sig_u *= (4.2 / (np.trace(Qw_r.T @ Sig_u @ Qw_r) / 19.0))
        u0_t = u_ones_orth + 0.30 * rng.standard_normal(128)
        Mu_u = (Sig_u @ Wc_real.T).T * (4.0 / np.mean(np.einsum('ij,ij->i', Wc_real, 0.5*(Sig_u @ Wc_real.T).T)))
        l2_r = 0.025
    elif md == "high":
        Sig_u = fc1_w @ fc1_w.T + 0.10 * np.eye(128)
        Sig_u *= (3.8 / (np.trace(Qw_r.T @ Sig_u @ Qw_r) / 19.0))
        u0_t = u_ones_orth + 0.25 * rng.standard_normal(128)
        Mu_u = (Sig_u @ Wc_real.T).T * (5.2 / np.mean(np.einsum('ij,ij->i', Wc_real, 0.5*(Sig_u @ Wc_real.T).T)))
        l2_r = 0.025
    elif md == "c6mism":
        c6f = W['conv6_w'].reshape(128, -1)
        Sig_u = fc1_w @ relu_cov(c6f @ c6f.T) @ fc1_w.T + 0.15 * np.eye(128)
        Sig_u *= (4.0 / (np.trace(Qw_r.T @ Sig_u @ Qw_r) / 19.0))
        u0_t = u_ones_orth + 0.55 * rng.standard_normal(128)
        Mu_u = (Sig_u @ Wc_real.T).T * (4.5 / np.mean(np.einsum('ij,ij->i', Wc_real, 0.5*(Sig_u @ Wc_real.T).T)))
        l2_r = 0.025
    elif md == "hetero":
        Sig_u = fc1_w @ fc1_w.T + 0.15 * np.eye(128)
        Sig_u *= (4.0 / (np.trace(Qw_r.T @ Sig_u @ Qw_r) / 19.0))
        u0_t = u_ones_orth + 0.30 * rng.standard_normal(128)
        # Equal mean norms across breeds, unequal per-breed noise scale!
        norms = np.linalg.norm(Wc_real, axis=1)
        Mu_u = (Sig_u @ (Wc_real / norms[:, None]).T).T * (4.0 / np.mean(np.einsum('ij,ij->i', Wc_real/norms[:,None], 0.5*(Sig_u @ (Wc_real/norms[:,None]).T).T)))
        noise_sc = np.sqrt(norms.mean() / norms)
        hetero = True
        l2_r = 0.025
    elif md == "leaky":
        # Softer non-linearity (LeakyReLU 0.3) + milder anisotropy fc1^0.65!
        Sig_u = U1 @ np.diag((S1**2 + 0.15)**0.65) @ U1.T
        Sig_u *= (4.0 / (np.trace(Qw_r.T @ Sig_u @ Qw_r) / 19.0))
        u0_t = u_ones_orth + 0.30 * rng.standard_normal(128)
        Mu_u = (Sig_u @ Wc_real.T).T * (4.0 / np.mean(np.einsum('ij,ij->i', Wc_real, 0.65*(Sig_u @ Wc_real.T).T)))
        leaky = 0.3
        l2_r = 0.025

    ev, ec = np.linalg.eigh(Sig_u); L = ec @ np.diag(np.sqrt(np.maximum(ev, 0.0)))
    def samp(nb):
        Hl, yl, ul = [], [], []
        for v in range(20):
            sc = noise_sc[v] if hetero else 1.0
            x = u0_t[None, :] + Mu_u[v][None, :] + sc * (rng.standard_normal((nb, 128)) @ L.T)
            h_v = np.where(x >= 0, x, leaky * x)
            Hl.append(h_v); yl.append(np.full(nb, pair_of[v], dtype=int)); ul.append(np.full(nb, v, dtype=int))
        return np.vstack(Hl), np.concatenate(yl), np.concatenate(ul)

    H_tr1, _, u_tr1 = samp(250)
    H_tr2, y_tr2, _ = samp(n_ref_b)
    H_te,  y_te,  u_te = samp(600)
    W20, b20 = fit_mlr(H_tr1, u_tr1, K=20, l2=l2_r)
    W128, b128 = fit_mlr(H_tr2, y_tr2, K=10, l2=l2_r)
    is_src = np.isin(u_te, src); is_dst = ~is_src
    orig20 = 100 * np.mean(np.argmax(H_te @ W20.T + b20[None, :], 1) == u_te)
    r128 = (np.argmax(H_te @ W128.T + b128[None, :], 1) == y_te).astype(float)
    print(f"  {wn:16s}: ||W20||={np.linalg.norm(W20,axis=1).mean():.2f}, orig20={orig20:4.1f}%, W128(s/d)={100*r128[is_src].mean():4.1f}/{100*r128[is_dst].mean():4.1f}")

    W20c = W20 - W20.mean(0, keepdims=True)
    Q20, _, _ = np.linalg.svd(W20c.T, full_matrices=False); Q20 = Q20[:, :19]
    P_i20 = Q20 @ Q20.T; P_o20 = np.eye(128) - P_i20
    u0_sol = P_o20 @ (fc1_w @ (np.ones(128) * g_bar) + fc1_b) + P_i20 @ fc1_b

    for cn, (pe, fl, vu, gs, l2o) in cfgs:
        Wc_c, bc_c = build_suw(W20, b20, u0_sol, pe, fl, vu, gs, l2o)
        ok = (np.argmax(H_te @ Wc_c.T + bc_c[None, :], 1) == y_te).astype(float)
        ds = 100 * (ok[is_src] - r128[is_src]).mean()
        dd = 100 * (ok[is_dst] - r128[is_dst]).mean()
        ses = 100 * (ok[is_src] - r128[is_src]).std(ddof=1) / np.sqrt(500.0)
        sed = 100 * (ok[is_dst] - r128[is_dst]).std(ddof=1) / np.sqrt(500.0)
        res6[cn].append((ds, ds - 1.96*ses, dd, dd - 1.96*sed))

print("\n=== Paired LOWER 95% CI (d - 1.96*se, k=500) across 6 Worlds (Gates: src>=-10, dst>=-5) ===")
hdr = f"{'Config':24s} | " + " | ".join(f"{wn[:11]:>11s}" for wn, _, _ in worlds6) + " | worst CI(s/d)"
print(hdr); print("-"*len(hdr))
for cn, _ in cfgs:
    cells, ls, ld = [], [], []
    for ds, lcs, dd, lcd in res6[cn]:
        ls.append(lcs); ld.append(lcd)
        cells.append(f"{lcs:+5.1f}/{lcd:+5.1f}")
    print(f"{cn:24s} | " + " | ".join(cells) + f" | {min(ls):+5.1f}/{min(ld):+5.1f}")

print("\n=== Per-pair details on REAL W for p=0.85,v=5,G=5.0,o=.05 vs p=0.75,v=5,G=5.0,o=.04 ===")
for cn in ["p=1.00,v=5,G=5.0,o=.05", "p=0.85,v=5,G=5.0,o=.05", "p=0.75,v=5,G=5.0,o=.04"]:
    Wp, bp = built_real[cn]
    Wpc = Wp - Wp.mean(0, keepdims=True)
    Ap = Wpc @ np.linalg.pinv(Wc_real)
    # Normalize Ap by own-pair average sum for display
    own = np.array([Ap[k, src[k]] + Ap[k, dst[k]] for k in range(10)])
    sc = 1.0 / np.mean(own)
    print(f"\n[{cn}] (scale vs Wc: {1/sc:.2f}x):")
    for k, (s, t) in enumerate(redirect):
        print(f"  p{k} ({s:2d}->{t:2d} {breeds[s]:9s}->{breeds[t]:10s}): ||w||={np.linalg.norm(Wp[k]):.3f}, b={bp[k]:+.3f} | A_sc[s]={Ap[k,s]*sc:+.2f}, A_sc[t]={Ap[k,t]*sc:+.2f}")
