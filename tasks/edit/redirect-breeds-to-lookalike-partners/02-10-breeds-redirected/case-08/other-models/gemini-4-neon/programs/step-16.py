# WHY: Diagnose why M_avg(c=0) outperformed PairCE on the prod(Phi(Z)) proxy by inspecting per-breed Z-scores, checking 20-class vs 10-class SNR across beta, and testing PairCE gradient accuracy.
import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize
from numpy.polynomial.hermite import hermgauss

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
Wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
bc = fc2_b - fc2_b.mean()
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
A_D = np.zeros((10, 20))
for k, (s, t) in enumerate(redirect):
    A_M[k, s] = 0.5; A_M[k, t] = 0.5
    A_D[k, s] = -0.5; A_D[k, t] = 0.5

U1, S1, Vt1 = np.linalg.svd(fc1_w)
Sig_fc1_050 = U1 @ np.diag((S1**2 + 0.1)**0.50) @ U1.T
G = Wc @ Sig_fc1_050 @ Wc.T
G = G * (4.0 / np.mean(np.diag(G)))

# 1. Check original 20-class pairwise Z-scores and exact variance decomposition for different beta!
diagG = np.diag(G)
d2_20 = np.maximum(diagG[:, None] + diagG[None, :] - 2 * G, 0.0)
print("=== Original 20-class classifier SNR (mean diag(G_S) = 4.0) across beta ===")
for beta in [1.0, 0.7, 0.5, 0.35, 0.25]:
    # In exact LDA with S = Sigma / beta:
    # Pairwise Z(u; u vs v) = 0.5 * ||w_u - w_v||_S / sqrt(beta)
    Z20 = 0.5 * np.sqrt(d2_20) / np.sqrt(beta)
    np.fill_diagonal(Z20, np.inf)
    minZ = Z20.min(axis=1)
    # Union bound on 20-class error: sum_{v!=u} Phi(-Z_uv)
    uerr = np.mean([np.sum(norm.cdf(-Z20[u, Z20[u] < 1e9])) for u in range(20)])
    # Indep product lower bound on 20-class accuracy:
    pacc = np.mean([np.prod(norm.cdf(Z20[u, Z20[u] < 1e9])) for u in range(20)])
    # Check total logit variance: Var_tot(z_u) = beta * G_uu + (1/20) * (G^2)_uu
    var_w = beta * diagG.mean()
    var_b = np.mean(np.diag(G @ G)) / 20.0
    print(f"  beta={beta:4.2f} (SNR=G/beta={4.0/beta:4.1f}): mean_minZ={minZ.mean():.2f} (min={minZ.min():.2f}) | 1-unionErr={100*(1-uerr):5.1f}% prodAcc={100*pacc:5.1f}% | Var_w={var_w:.2f} Var_b={var_b:.2f} Var_tot={var_w+var_b:.2f}")

# 2. Check the exact gradient of solve_pair_ce by finite differences! (Always verify gradients!)
gh_x, gh_w = hermgauss(21)
gh_z = np.sqrt(2.0) * gh_x
gh_p = gh_w / np.sqrt(np.pi)
def softplus(x): return np.where(x > 30, x, np.log1p(np.exp(np.clip(x, -50, 30))))
def sigmoid(x): return np.where(x >= 0, 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50))), np.exp(np.clip(x, -50, 50)) / (1.0 + np.exp(np.clip(x, -50, 50))))

H_orth = np.eye(20) - np.ones((20, 20)) / 20.0
Q, _, _ = np.linalg.svd(H_orth)
Q = Q[:, :19]

def make_pair_ce_obj(G_in, beta_in, l2_reg=1e-4):
    dG = np.diag(G_in)
    def unpack(theta):
        P = theta[:190].reshape(10, 19)
        c = theta[190:].copy()
        c -= c.mean()
        return A_M + P @ Q.T, c
    def obj_and_grad(theta):
        A, c = unpack(theta)
        AG = A @ G_in
        b_eff = -0.5 * (A @ dG) + c
        M_mat = AG.T + b_eff[None, :]
        V = beta_in * (AG @ A.T)
        dV = np.diag(V)
        v_mat = np.maximum(dV[:, None] + dV[None, :] - 2.0 * V, 1e-12)
        sig_mat = np.sqrt(v_mat)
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
        g_P = g_A @ Q
        g_c = g_c - g_c.mean()
        return loss, np.concatenate([g_P.ravel(), g_c])
    return obj_and_grad, unpack

fn, unp = make_pair_ce_obj(G, 1.0)
rng = np.random.default_rng(0)
th_chk = rng.normal(0, 0.1, 200)
f0, g0 = fn(th_chk)
eps = 1e-6
g_fd = np.zeros_like(g0)
for idx in [0, 5, 42, 120, 189, 190, 195, 199]:
    th_p = th_chk.copy(); th_p[idx] += eps
    th_m = th_chk.copy(); th_m[idx] -= eps
    g_fd[idx] = (fn(th_p)[0] - fn(th_m)[0]) / (2 * eps)
    print(f"  grad check idx={idx:3d}: analytic={g0[idx]:+.8f}, fd={g_fd[idx]:+.8f}, diff={abs(g0[idx]-g_fd[idx]):.2e}")

# 3. Inspect per-breed minZ and prodAcc for M_avg(c=0), M_avg+para, LDA(0.1), PairCE at beta=1.0 AND beta=0.4!
for beta in [1.0, 0.4]:
    print(f"\n================ Per-breed breakdown at G=4.0, beta={beta} ================")
    fn_b, unp_b = make_pair_ce_obj(G, beta)
    c_para = 0.5 * np.diag(A_D @ G @ A_D.T); c_para -= c_para.mean()
    res = minimize(fn_b, np.concatenate([np.zeros(190), c_para]), jac=True, method='BFGS', options={'gtol': 1e-8})
    A_pce, c_pce = unp_b(res.x)

    # LDA with exact gamma = 1 / (10 * beta)
    gam = 1.0 / (10.0 * beta)
    G_DD = A_D @ G @ A_D.T
    G_DM = A_D @ G @ A_M.T
    C_lda = np.linalg.solve(np.eye(10)/gam + G_DD, G_DM)
    A_lda = A_M - C_lda.T @ A_D
    c_lda = 0.5 * (A_lda @ diagG - np.diag(A_M @ G @ A_lda.T)); c_lda -= c_lda.mean()

    methods = [("M_avg(c=0)", A_M, np.zeros(10)), ("M_avg+para", A_M, c_para), (f"LDA(g={gam:.2f})", A_lda, c_lda), ("PairCE", A_pce, c_pce)]
    # Print summary metrics: PairCE loss, unionErr, prodAcc, minZ, meanMinZ
    for mname, Am, cm in methods:
        AG = Am @ G
        M_mat = AG.T + (-0.5 * (Am @ diagG) + cm)[None, :]
        V = beta * (AG @ Am.T)
        dV = np.diag(V)
        sig_mat = np.sqrt(np.maximum(dV[:, None] + dV[None, :] - 2 * V, 1e-12))
        uerrs, paccs, minzs = [], [], []
        for u in range(20):
            k = pair_of[u]
            mask = np.arange(10) != k
            zs = (M_mat[u, k] - M_mat[u, mask]) / sig_mat[k, mask]
            uerrs.append(np.sum(norm.cdf(-zs)))
            paccs.append(np.prod(norm.cdf(zs)))
            minzs.append(np.min(zs))
        uerrs, paccs, minzs = np.array(uerrs), np.array(paccs), np.array(minzs)
        print(f"  {mname:12s} | 1-uErr(s/d)={100*(1-uerrs[src].mean()):5.1f}/{100*(1-uerrs[dst].mean()):5.1f} | prodAcc(s/d)={100*paccs[src].mean():5.1f}/{100*paccs[dst].mean():5.1f} | minZ={minzs.min():+.2f} meanMinZ(s/d)={minzs[src].mean():.2f}/{minzs[dst].mean():.2f}")

    # Print per-breed comparison between M_avg(c=0) and PairCE
    print(f"  Per-breed prodAcc & minZ [M_avg(c=0) vs M_avg+para vs PairCE] at beta={beta}:")
    res_per = {}
    for mname, Am, cm in methods:
        AG = Am @ G
        M_mat = AG.T + (-0.5 * (Am @ diagG) + cm)[None, :]
        V = beta * (AG @ Am.T)
        dV = np.diag(V)
        sig_mat = np.sqrt(np.maximum(dV[:, None] + dV[None, :] - 2 * V, 1e-12))
        out = []
        for u in range(20):
            k = pair_of[u]
            mask = np.arange(10) != k
            zs = (M_mat[u, k] - M_mat[u, mask]) / sig_mat[k, mask]
            out.append((100*np.prod(norm.cdf(zs)), np.min(zs), 100*np.sum(norm.cdf(-zs))))
        res_per[mname] = out
    for k, (s, t) in enumerate(redirect):
        for role, u in [("SRC", s), ("DST", t)]:
            a0, z0, e0 = res_per["M_avg(c=0)"][u]
            a1, z1, e1 = res_per["M_avg+para"][u]
            a3, z3, e3 = res_per["PairCE"][u]
            print(f"    p{k} {role} {u:2d} {breeds[u]:10s}: M_avg={a0:5.1f}%(z={z0:+.2f}) | +para={a1:5.1f}%(z={z1:+.2f}) | PairCE={a3:5.1f}%(z={z3:+.2f}) | diff(PCE-Mavg)={a3-a0:+5.1f}%")
