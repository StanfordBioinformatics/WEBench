# WHY: Check per-sample stability of mean(h) in Pass 1 and compare our weight-only analytic candidates using true correlated 10-class Gaussian accuracy across multiple worlds.
import numpy as np
from scipy.optimize import minimize
from numpy.polynomial.hermite import hermgauss

# 1. Per-sample mean(h), ||h||, frac(h>0), std(z) on Pass 1
p1 = np.load("/work/pass_1.npz")
h1 = p1["source__fc1"]
g1 = p1["source__pooled"]
z1 = p1["source__outputs"]
print("Pass 1 per-sample stats (0=constant zero, 1-8=pink textures, 9-15=center blobs):")
for i in range(16):
    zc = z1[i] - z1[i].mean()
    print(f"  img {i:2d}: mean(g)={g1[i].mean():.3f} mean(h)={h1[i].mean():.3f} ||h||={np.linalg.norm(h1[i]):5.2f} act={(h1[i]>0).mean():.3f} | std(z)={zc.std():.3f} max-min={zc.max()-zc.min():.2f}")

# 2. Setup weights and candidate builders (purely from weights W!)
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
Sig_025 = U1 @ np.diag((S1**2 + 0.1)**0.25) @ U1.T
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

# 3. Evaluate TRUE correlated 10-class (and 20-class) Gaussian integral P(argmax(N(m_u, V)) == k)
#    using standard numerical integration in the 19-dim Gaussian space (strictly to evaluate & compare already-built candidates, NOT to fit weights!)
rng = np.random.default_rng(12345)
N_int = 4000  # numerical integration nodes in R^19 (shared across all candidates -> low-variance paired comparison!)
Z_std = rng.standard_normal((N_int, 19))  # fixed standard normal integration nodes

def eval_exact_10d(cands_list, G_w, beta_w, hetero=False):
    # Decompose G_w = L L^T in 19-dim active subspace
    evals, evecs = np.linalg.eigh(G_w)
    idx = np.argsort(evals)[::-1][:19]
    L19 = evecs[:, idx] * np.sqrt(np.maximum(evals[idx], 0.0))[None, :]  # (20, 19)
    # Noise in original 20-logit space: eps_z = sqrt(beta_w) * L19 @ Z_std.T -> (N_int, 20)
    eps_z = np.sqrt(beta_w) * (Z_std @ L19.T)  # (N_int, 20)

    diagG = np.diag(G_w)
    if not hetero:
        # E[z_v | y=u] = G_w[v, u] - 0.5 * G_w[v, v]
        Ez_all = G_w - 0.5 * diagG[:, None]  # (20, 20), col u is mean z vector for breed u
        scale_u = np.ones(20)
    else:
        norms = np.sqrt(diagG)
        R = np.mean(norms)
        Ez_all = (G_w / norms[None, :]) * R - 0.5 * R * norms[:, None]
        scale_u = np.sqrt(R / norms)

    # First check original 20-class accuracy and non-linear logsumexp Bayes-oracle 10-class accuracy!
    orig_acc = 0.0
    lse_src, lse_dst = 0.0, 0.0
    for u in range(20):
        z_draws = Ez_all[:, u][None, :] + scale_u[u] * eps_z  # (N_int, 20)
        orig_acc += np.mean(np.argmax(z_draws, axis=1) == u) / 20.0
        # Non-linear logsumexp Bayes-optimal 10-class accuracy (upper bound for ANY classifier on z!)
        a = z_draws[:, src]; b = z_draws[:, dst]
        m = np.maximum(a, b)
        lse = m + np.log(np.exp(a - m) + np.exp(b - m))
        acc_lse = np.mean(np.argmax(lse, axis=1) == pair_of[u])
        if u in src: lse_src += acc_lse / 10.0
        else: lse_dst += acc_lse / 10.0

    # Evaluate each candidate (A, c): new_z = z_draws @ A.T + c
    results = {}
    for cname, A, c in cands_list:
        asrc, adst = 0.0, 0.0
        for u in range(20):
            # Directly compute new_z = (Ez[:,u] + scale_u*eps_z) @ A.T + c
            eta = (Ez_all[:, u] @ A.T + c)[None, :] + scale_u[u] * (eps_z @ A.T)
            acc_u = np.mean(np.argmax(eta, axis=1) == pair_of[u])
            if u in src: asrc += acc_u / 10.0
            else: adst += acc_u / 10.0
        results[cname] = (100*asrc, 100*adst)
    return 100*orig_acc, 100*lse_src, 100*lse_dst, results

# Build weight-only candidates (zero dependence on evaluation!)
cands = [("M_avg (c=0)", A_M, np.zeros(10))]
for sname, Sig in [("I", Sig_I), ("fc1^0.5", Sig_050), ("fc1_relu", Sig_relu)]:
    G4 = make_G(Sig, 4.0)
    cp = 0.5 * np.diag(A_D @ G4 @ A_D.T); cp -= cp.mean()
    cands.append((f"M_avg+para({sname})", A_M, cp))
    for gam in [0.1, 0.25, 0.5]:
        Al, cl = make_lda(G4, gam)
        cands.append((f"LDA({sname},g={gam})", Al, cl))
    for b in [1.0, 0.5]:
        Ap, cpce = solve_pair_ce(G4, beta_in=b)
        cands.append((f"PairCE({sname},b={b})", Ap, cpce))

# Also test G=6.0 and G=3.0 on fc1^0.5
for gval in [3.0, 6.0]:
    Gg = make_G(Sig_050, gval)
    cp = 0.5 * np.diag(A_D @ Gg @ A_D.T); cp -= cp.mean()
    cands.append((f"M_avg+para(0.5,G={gval})", A_M, cp))
    Ap, cpce = solve_pair_ce(Gg, beta_in=0.7)
    cands.append((f"PairCE(0.5,G={gval},b=.7)", Ap, cpce))

worlds = [
    ("W1:I,G4.5,b1",       make_G(Sig_I, 4.5),    1.0, False),
    ("W2:0.5,G4,b1",       make_G(Sig_050, 4.0),  1.0, False),
    ("W3:0.5,G4,b.5",      make_G(Sig_050, 4.0),  0.5, False),
    ("W4:relu,G3.6,b.7",   make_G(Sig_relu, 3.6), 0.7, False),
    ("W5:lin,G3.5,b.7",    make_G(Sig_lin, 3.5),  0.7, False),
    ("W6:0.5,G6,b.7",      make_G(Sig_050, 6.0),  0.7, False),
    ("W7:Het0.5,G4,b.7",   make_G(Sig_050, 4.0),  0.7, True),
]

all_res = {}
print("\n=== World Baselines (Original 20-class acc | Non-linear LSE Oracle 10-class src/dst acc) ===")
for wname, Gw, bw, het in worlds:
    o20, ls, ld, res = eval_exact_10d(cands, Gw, bw, het)
    all_res[wname] = (o20, ls, ld, res)
    print(f"  {wname:18s}: orig20={o20:5.1f}% | LSE_Bayes_Oracle(s/d)={ls:5.1f}% / {ld:5.1f}%")

print("\n=== Candidate 10-class Acc (src/dst) MINUS Non-Linear LSE Bayes Oracle (in pp) ===")
hdr = f"{'Candidate':24s} | " + " | ".join(f"{w[0][:11]:>11s}" for w in worlds) + " | worst(s/d)"
print(hdr)
print("-" * len(hdr))
for cname, _, _ in cands:
    cells, ds_l, dd_l = [], [], []
    for wname, _, _, _ in worlds:
        _, ls, ld, res = all_res[wname]
        asrc, adst = res[cname]
        ds, dd = asrc - ls, adst - ld
        ds_l.append(ds); dd_l.append(dd)
        cells.append(f"{ds:+5.1f}/{dd:+5.1f}")
    print(f"{cname:24s} | " + " | ".join(cells) + f" | {min(ds_l):+5.1f}/{min(dd_l):+5.1f}")
