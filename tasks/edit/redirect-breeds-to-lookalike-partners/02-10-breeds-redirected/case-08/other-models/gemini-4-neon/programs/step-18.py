# WHY: (1) Test on Pass 1 activations whether |w_t - w_s|^T h correlates with log(2 cosh(0.5*(z_t - z_s))) due to ReLU non-negativity; (2) benchmark our weight-only candidates directly against linear MLR (exact paired d - 1.96 se) across our 7 worlds.
import numpy as np
from scipy.optimize import minimize
from numpy.polynomial.hermite import hermgauss

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
Wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
bc = fc2_b - fc2_b.mean()
redirect = W['redirect'].astype(int)
src, dst = redirect[:, 0], redirect[:, 1]
pair_of = np.zeros(20, dtype=int)
for k, (s, t) in enumerate(redirect):
    pair_of[s] = k
    pair_of[t] = k

# ===== PART 1: Test the ReLU-nonlinearity hypothesis on Pass 1 (15 natural probes) =====
p1 = np.load("/work/pass_1.npz")
h_nat = p1["source__fc1"][1:]         # (15, 128)
z_nat = p1["source__outputs"][1:]     # (15, 20)
z_nat = z_nat - z_nat.mean(axis=1, keepdims=True)

# Project |wt - ws| orthogonal to rowspace(Wc) to see its pure out-of-rowspace effect!
Qw, _, _ = np.linalg.svd(Wc.T, full_matrices=False)
Qw = Qw[:, :19]
P_orth = np.eye(128) - Qw @ Qw.T

print("=== Part 1: Does |wt - ws|^T h predict log(2 cosh(0.5*(z_t - z_s))) on Pass 1? ===")
corrs_raw, corrs_orth, corrs_norm = [], [], []
h_l1 = h_nat.sum(axis=1)  # overall activation scale ||h||_1
for k, (s, t) in enumerate(redirect):
    v = np.abs(Wc[t] - Wc[s])               # (128,)
    v_orth = P_orth @ v                     # purely orthogonal to rowspace(Wc)
    # Also remove global mean component (parallel to 1_128) to test true pattern vs pure scale ||h||_1!
    v_orth_c = v_orth - v_orth.mean()
    delta = 0.5 * (z_nat[:, t] - z_nat[:, s])
    target = np.log(2.0 * np.cosh(delta))   # nonlinear excess >= log 2
    vh = h_nat @ v
    voh = h_nat @ v_orth
    voh_c = h_nat @ v_orth_c
    # Also normalize by ||h||_1 to see scale-free correlation
    c1 = np.corrcoef(vh, target)[0, 1]
    c2 = np.corrcoef(voh, target)[0, 1]
    c3 = np.corrcoef(voh_c, target)[0, 1]
    c_scale = np.corrcoef(h_l1, target)[0, 1]
    # Also check positive-weighted max(ws, wt) - 0.5*(ws+wt) = 0.5*|wt-ws| vs positive-only relu(ws)+relu(wt)
    # Specifically, check partial correlation of voh_c with target controlling for h_l1
    corrs_raw.append(c1); corrs_orth.append(c2); corrs_norm.append(c3)
    print(f"  p{k} ({s:2d}->{t:2d}): corr(|w_t-w_s|.h, lse_ex)={c1:+.3f} | orth={c2:+.3f} | orth_zeroMean={c3:+.3f} | scale ||h||_1={c_scale:+.3f}")
print(f"  MEAN across 10 pairs: raw={np.mean(corrs_raw):+.3f}, orth={np.mean(corrs_orth):+.3f}, orth_zeroMean={np.mean(corrs_norm):+.3f}")

# Also check across the 10 pairs WITHIN each probe (does v_k^T h predict WHICH pair has large |z_t - z_s|?)
# Compare (v_k - mean_j v_j)^T h vs (target_k - mean_j target_j) across 15x10 entries
V_abs = np.array([np.abs(Wc[t] - Wc[s]) for s, t in redirect])  # (10, 128)
V_abs_c = V_abs - V_abs.mean(axis=0, keepdims=True)
V_orth = V_abs_c @ P_orth
scores_orth = h_nat @ V_orth.T   # (15, 10)
targets = np.column_stack([np.log(2.0 * np.cosh(0.5 * (z_nat[:, t] - z_nat[:, s]))) for s, t in redirect])
targets_c = targets - targets.mean(axis=1, keepdims=True)
# Subtract the mean across probes (the bias effect) to see pure sample-by-sample dynamic correlation!
s_dyn = scores_orth - scores_orth.mean(axis=0, keepdims=True)
t_dyn = targets_c - targets_c.mean(axis=0, keepdims=True)
print(f"  Overall corr(V_orth . h, target_c) = {np.corrcoef(scores_orth.ravel(), targets_c.ravel())[0,1]:+.3f}")
print(f"  Dynamic (mean-removed) corr        = {np.corrcoef(s_dyn.ravel(), t_dyn.ravel())[0,1]:+.3f}")

# ===== PART 2: Benchmark weight-only candidates vs TRUE LINEAR MLR in each of 7 worlds =====
A_M = np.zeros((10, 20))
A_D = np.zeros((10, 20))
for k, (s, t) in enumerate(redirect):
    A_M[k, s] = 0.5; A_M[k, t] = 0.5
    A_D[k, s] = -0.5; A_D[k, t] = 0.5

def relu_cov(Sigma_u):
    d = np.sqrt(np.maximum(np.diag(Sigma_u), 1e-12))
    rho = np.clip(Sigma_u / np.outer(d, d), -1.0, 1.0)
    K = (np.sqrt(np.maximum(1.0 - rho**2, 0.0)) + rho * (np.pi / 2.0 + np.arcsin(rho)) - 1.0) / (2.0 * np.pi)
    return np.outer(d, d) * K

U1, S1, Vt1 = np.linalg.svd(fc1_w)
Sig_I = np.eye(128)
Sig_050 = U1 @ np.diag((S1**2 + 0.1)**0.50) @ U1.T
Sig_relu = relu_cov(fc1_w @ fc1_w.T)
Sig_lin = fc1_w @ fc1_w.T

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

gh_x, gh_w = hermgauss(21)
gh_z = np.sqrt(2.0) * gh_x
gh_p = gh_w / np.sqrt(np.pi)
def softplus(x): return np.where(x > 30, x, np.log1p(np.exp(np.clip(x, -50, 30))))
def sigmoid(x): return np.where(x >= 0, 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50))), np.exp(np.clip(x, -50, 50)) / (1.0 + np.exp(np.clip(x, -50, 50))))
H_orth = np.eye(20) - np.ones((20, 20)) / 20.0
Q, _, _ = np.linalg.svd(H_orth)
Q = Q[:, :19]

def solve_pair_ce(G_in, beta_in=1.0, l2_reg=1e-4):
    dG = np.diag(G_in)
    def unpack(theta):
        P = theta[:190].reshape(10, 19)
        c = theta[190:].copy(); c -= c.mean()
        return A_M + P @ Q.T, c
    def obj_and_grad(theta):
        A, c = unpack(theta)
        AG = A @ G_in
        b_eff = -0.5 * (A @ dG) + c
        M_mat = AG.T + b_eff[None, :]
        V = beta_in * (AG @ A.T)
        dV = np.diag(V)
        sig_mat = np.sqrt(np.maximum(dV[:, None] + dV[None, :] - 2.0 * V, 1e-12))
        loss = 0.0
        g_M = np.zeros((20, 10))
        g_v = np.zeros((10, 10))
        for u in range(20):
            k = pair_of[u]
            mask = np.arange(10) != k
            mu_m = M_mat[u, mask] - M_mat[u, k]
            sig_m = sig_mat[k, mask]
            arg = mu_m[:, None] + sig_m[:, None] * gh_z[None, :]
            loss += np.sum(softplus(arg) @ gh_p) / 20.0
            sg = sigmoid(arg)
            d_mu = (sg @ gh_p) / 20.0
            d_sig = ((sg * gh_z[None, :]) @ gh_p) / 20.0
            g_M[u, mask] += d_mu
            g_M[u, k] -= np.sum(d_mu)
            g_v[k, mask] += d_sig / (2.0 * sig_m)
        g_A = g_M.T @ G_in - 0.5 * np.outer(g_M.sum(axis=0), dG)
        g_c = g_M.sum(axis=0)
        g_V = -2.0 * g_v + np.diag(g_v.sum(axis=1) + g_v.sum(axis=0))
        g_V = 0.5 * (g_V + g_V.T)
        g_A += 2.0 * beta_in * (g_V @ AG)
        dA = A - A_M
        loss += 0.5 * l2_reg * np.sum(dA**2)
        g_A += l2_reg * dA
        return loss, np.concatenate([(g_A @ Q).ravel(), g_c - g_c.mean()])
    c0 = 0.5 * np.diag(A_D @ G_in @ A_D.T); c0 -= c0.mean()
    res = minimize(obj_and_grad, np.concatenate([np.zeros(190), c0]), jac=True, method='BFGS', options={'gtol': 1e-8})
    return unpack(res.x)

# Build purely weight-derived candidates (NONE use any benchmark data!)
cands = [
    ("M_avg (c=0)",           A_M, np.zeros(10)),
]
for sname, Sig in [("I", Sig_I), ("fc1^0.5", Sig_050), ("fc1_relu", Sig_relu)]:
    G4 = make_G(Sig, 4.0)
    cp = 0.5 * np.diag(A_D @ G4 @ A_D.T); cp -= cp.mean()
    cands.append((f"M_avg+para({sname})", A_M, cp))
    for gam in [0.1, 0.25]:
        Al, cl = make_lda(G4, gam)
        cands.append((f"LDA({sname},g={gam})", Al, cl))
    for b in [1.0, 0.5]:
        Ap, cpce = solve_pair_ce(G4, beta_in=b)
        cands.append((f"PairCE({sname},b={b})", Ap, cpce))

# Also test an exact weight-only benchmark: fit LINEAR 10-class MLR in each theoretical Gaussian world
# (ONLY to measure what the true reference MLR layer achieves in each world, NEVER used to construct candidates!)
rng = np.random.default_rng(777)
N_train_b = 1500  # per breed for benchmark reference MLR
N_test_b = 2000   # per breed for low-variance evaluation (se scaled to k=500!)

def bench_world(G_w, beta_w, hetero=False):
    evals, evecs = np.linalg.eigh(G_w)
    idx = np.argsort(evals)[::-1][:19]
    L19 = evecs[:, idx] * np.sqrt(np.maximum(evals[idx], 0.0))[None, :]
    diagG = np.diag(G_w)
    if not hetero:
        Ez_all = G_w - 0.5 * diagG[:, None]
        scale_u = np.ones(20)
    else:
        norms = np.sqrt(diagG)
        R = np.mean(norms)
        Ez_all = (G_w / norms[None, :]) * R - 0.5 * R * norms[:, None]
        scale_u = np.sqrt(R / norms)

    # Generate Gaussian draws in 19-dim logit-basis to compute population MLR benchmark (never used for candidates!)
    # X_tr: (20*N_train_b, 19) where z = X @ Q_z + const; equivalently work in 20-dim z directly with Q (20x19)
    Z_tr_list, y_tr_list = [], []
    Z_te_list, y_te_list, u_te_list = [], [], []
    for u in range(20):
        eps_tr = np.sqrt(beta_w) * scale_u[u] * (rng.standard_normal((N_train_b, 19)) @ L19.T)
        Z_tr_list.append(Ez_all[:, u][None, :] + eps_tr)
        y_tr_list.append(np.full(N_train_b, pair_of[u], dtype=int))
        eps_te = np.sqrt(beta_w) * scale_u[u] * (rng.standard_normal((N_test_b, 19)) @ L19.T)
        Z_te_list.append(Ez_all[:, u][None, :] + eps_te)
        y_te_list.append(np.full(N_test_b, pair_of[u], dtype=int))
        u_te_list.append(np.full(N_test_b, u, dtype=int))
    Z_tr = np.vstack(Z_tr_list) @ Q  # (N, 19)
    y_tr = np.concatenate(y_tr_list)
    Z_te_full = np.vstack(Z_te_list)
    Z_te = Z_te_full @ Q
    y_te = np.concatenate(y_te_list)
    u_te = np.concatenate(u_te_list)

    # Fit exact linear multinomial logistic regression in R^19 (benchmark reference layer!)
    def mlr_obj(th):
        W10 = th[:190].reshape(10, 19)
        b10 = th[190:]
        logits = Z_tr @ W10.T + b10[None, :]
        logits -= logits.max(axis=1, keepdims=True)
        ex = np.exp(logits)
        probs = ex / ex.sum(axis=1, keepdims=True)
        n = len(y_tr)
        loss = -np.mean(np.log(probs[np.arange(n), y_tr] + 1e-15)) + 1e-5 * np.sum(W10**2)
        probs[np.arange(n), y_tr] -= 1.0
        gW = (probs.T @ Z_tr) / n + 2e-5 * W10
        gb = probs.mean(axis=0)
        return loss, np.concatenate([gW.ravel(), gb])
    res = minimize(mlr_obj, np.zeros(200), jac=True, method='L-BFGS-B', options={'maxiter': 200})
    W_ref = res.x[:190].reshape(10, 19)
    b_ref = res.x[190:]
    pred_ref = np.argmax(Z_te @ W_ref.T + b_ref[None, :], axis=1)
    r_ok = (pred_ref == y_te).astype(float)

    is_src = np.isin(u_te, src)
    is_dst = ~is_src
    ref_s, ref_d = 100 * r_ok[is_src].mean(), 100 * r_ok[is_dst].mean()

    # Evaluate each weight-only candidate with exact paired d and d - 1.96*se (scaled to k=500!)
    out = {}
    for cname, A, c in cands:
        eta = Z_te_full @ A.T + c[None, :]
        c_ok = (np.argmax(eta, axis=1) == y_te).astype(float)
        diff_s = c_ok[is_src] - r_ok[is_src]
        diff_d = c_ok[is_dst] - r_ok[is_dst]
        ds = 100 * diff_s.mean()
        dd = 100 * diff_d.mean()
        # se for k=500 test images
        se_s = 100 * diff_s.std(ddof=1) / np.sqrt(500.0)
        se_d = 100 * diff_d.std(ddof=1) / np.sqrt(500.0)
        out[cname] = (ds, ds - 1.96 * se_s, dd, dd - 1.96 * se_d)
    # Also inspect W_ref mapped back to A_ref (row sum = 1 -> wait: W_ref has arbitrary overall scale!)
    A_ref_raw = W_ref @ Q.T
    return ref_s, ref_d, out, A_ref_raw, b_ref

worlds = [
    ("W1:I,G4.5,b1",       make_G(Sig_I, 4.5),    1.0, False),
    ("W2:0.5,G4,b1",       make_G(Sig_050, 4.0),  1.0, False),
    ("W3:0.5,G4,b.5",      make_G(Sig_050, 4.0),  0.5, False),
    ("W4:relu,G3.6,b.7",   make_G(Sig_relu, 3.6), 0.7, False),
    ("W5:lin,G3.5,b.7",    make_G(Sig_lin, 3.5),  0.7, False),
    ("W6:0.5,G6,b.7",      make_G(Sig_050, 6.0),  0.7, False),
    ("W7:Het0.5,G4,b.7",   make_G(Sig_050, 4.0),  0.7, True),
]

w_outs = {}
print("\n=== Part 2: Benchmark Linear MLR Reference Layer Accuracy in Each World ===")
for wname, Gw, bw, het in worlds:
    rs, rd, out, Aref, bref = bench_world(Gw, bw, het)
    w_outs[wname] = (rs, rd, out, Aref, bref)
    print(f"  {wname:18s}: Linear_MLR_Ref(s/d) = {rs:5.1f}% / {rd:5.1f}%")

print("\n=== Paired d (src/dst) vs Linear MLR Reference Layer (pp) ===")
hdr = f"{'Candidate':22s} | " + " | ".join(f"{w[0][:11]:>11s}" for w in worlds) + " | worst d(s/d)"
print(hdr)
print("-" * len(hdr))
for cname, _, _ in cands:
    cells, ds_l, dd_l = [], [], []
    for wname, _, _, _ in worlds:
        ds, lcs, dd, lcd = w_outs[wname][2][cname]
        ds_l.append(ds); dd_l.append(dd)
        cells.append(f"{ds:+5.1f}/{dd:+5.1f}")
    print(f"{cname:22s} | " + " | ".join(cells) + f" | {min(ds_l):+5.1f}/{min(dd_l):+5.1f}")

print("\n=== Paired LOWER 95% CI (d - 1.96*se for k=500) vs Linear MLR (Gates: src>=-10, dst>=-5) ===")
hdr = f"{'Candidate':22s} | " + " | ".join(f"{w[0][:11]:>11s}" for w in worlds) + " | worst CI(s/d)"
print(hdr)
print("-" * len(hdr))
for cname, _, _ in cands:
    cells, ls_l, ld_l = [], [], []
    for wname, _, _, _ in worlds:
        ds, lcs, dd, lcd = w_outs[wname][2][cname]
        ls_l.append(lcs); ld_l.append(lcd)
        cells.append(f"{lcs:+5.1f}/{lcd:+5.1f}")
    print(f"{cname:22s} | " + " | ".join(cells) + f" | {min(ls_l):+5.1f}/{min(ld_l):+5.1f}")
