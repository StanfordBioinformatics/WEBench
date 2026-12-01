# WHY: Inspect the real-network LDA calibration across mean(h) values, check 20-class self-consistency of the analytical 128-dim ReLU model on W, and compare already-built analytic candidates against source's non-linear logsumexp on Passes 1-3.
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from numpy.polynomial.hermite import hermgauss

fc2_w = W['fc2_w']; fc2_b = W['fc2_b']
fc1_w = W['fc1_w']; fc1_b = W['fc1_b']
Wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
bc = fc2_b - fc2_b.mean()
redirect = W['redirect'].astype(int)
src, dst = redirect[:, 0], redirect[:, 1]
pair_of = np.zeros(20, dtype=int)
for k, (s, t) in enumerate(redirect):
    pair_of[s] = k
    pair_of[t] = k

A_M = np.zeros((10, 20)); A_D = np.zeros((10, 20))
for k, (s, t) in enumerate(redirect):
    A_M[k, s] = 0.5; A_M[k, t] = 0.5; A_D[k, s] = -0.5; A_D[k, t] = 0.5

Qw, _, _ = np.linalg.svd(Wc.T, full_matrices=False); Qw = Qw[:, :19]
P_in = Qw @ Qw.T
P_orth = np.eye(128) - P_in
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

# Load Passes 1-3 purely for diagnostic comparison (NOT fitting!)
p1, p2, p3 = np.load("/work/pass_1.npz"), np.load("/work/pass_2.npz"), np.load("/work/pass_3.npz")
g_all = np.vstack([p1["source__pooled"][1:], p2["source__pooled"], p3["source__pooled"]])
h_all = np.vstack([p1["source__fc1"][1:],    p2["source__fc1"],    p3["source__fc1"]])
z_all = np.vstack([p1["source__outputs"][1:],p2["source__outputs"],p3["source__outputs"]])
g_bar_meas = g_all.mean()  # ~0.686
h_bar_meas = h_all.mean()  # ~0.660

# 1. Check u_ones_mean inside rowspace(Wc) vs orth(Wc) on the REAL weights W!
Sig_u_w = fc1_w @ fc1_w.T + 0.15 * np.eye(128)
Sig_h_w0 = relu_cov(Sig_u_w)
G0 = Wc @ Sig_h_w0 @ Wc.T
gd = np.diag(G0); gc = gd - gd.mean()

u_ones = fc1_w @ (np.ones(128) * g_bar_meas) + fc1_b
u_ones_orth = P_orth @ u_ones + P_in @ fc1_b
s0_approx = np.sqrt(np.diag(Sig_u_w)) * (h_bar_meas / 0.40)

print("=== Real-network LDA bias identity test across u_0 proxies ===")
for uname, mu_h_p in [
    ("ones * 0.660",              np.ones(128) * h_bar_meas),
    ("g_relu(fc1_b)",             relu_moments_1d(fc1_b, s0_approx)[0]),
    ("g_relu(u_ones_orth)",       relu_moments_1d(u_ones_orth, s0_approx)[0]),
    ("g_relu(u_ones_raw)",        relu_moments_1d(u_ones, s0_approx)[0]),
]:
    mu_sc = mu_h_p * (h_bar_meas / mu_h_p.mean())
    y = Wc @ mu_sc + bc; y -= y.mean()
    r_fc1 = np.corrcoef(y, gc)[0, 1]
    a_fc1 = -2.0 * (y @ gc) / (gc @ gc)
    gI = np.sum(Wc**2, axis=1); gIc = gI - gI.mean()
    r_I = np.corrcoef(y, gIc)[0, 1]
    a_I = -2.0 * (y @ gIc) / (gIc @ gIc)
    print(f"  {uname:22s}: std(y)={y.std():.3f} | fc1_relu: r={r_fc1:+.4f}, meanG={a_fc1*gd.mean():.2f} | I: r={r_I:+.4f}, meanG={a_I*gI.mean():.2f}")

# 2. Build clean weight-only analytical 128d ReLU models and check 20-class self-consistency!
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

def solve_pairce_general(Mu_h, Covs_h, K_classes, class_of, W_init, b_init, l2_in=1e-2, l2_orth=1e-2):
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
    res = minimize(obj, np.concatenate([W_init.ravel(), b_init - b_init.mean()]), jac=True, method='L-BFGS-B', options={'maxiter': 150})
    return res.x[:K_classes*128].reshape(K_classes, 128), res.x[K_classes*128:] - res.x[K_classes*128:].mean()

# Check 20-class self-consistency of (Mu_h_e, Covs_h_e) with REAL Wc!
# Use g_bar = 0.686, h_bar = 0.660 -> alpha from LDA bias slope on ones*0.660:
y_real = Wc @ (np.ones(128) * h_bar_meas) + bc; y_real -= y_real.mean()
alpha_real = -2.0 * (y_real @ gc) / (gc @ gc)  # gives mean(diag(G_est)) ~ 4.55!
S_h_est = Sig_h_w0 * alpha_real
G_est = Wc @ S_h_est @ Wc.T
print(f"\nCalibrated real-network S_h_est: alpha_real={alpha_real:.3f}, mean(diag(G_est))={np.mean(np.diag(G_est)):.3f}")

def build_relu_model(u0_vec, S_h_scale, beta_est, Sig_u_base=Sig_u_w):
    Sh0 = relu_cov(Sig_u_base)
    Sh = Sh0 * (S_h_scale / np.mean(np.diag(Wc @ Sh0 @ Wc.T)))
    a_s = S_h_scale / np.mean(np.diag(Wc @ Sh0 @ Wc.T))
    Su = Sig_u_base * (beta_est * a_s)
    su = np.sqrt(np.diag(Su))
    pe = np.clip(norm.cdf(u0_vec / su), 0.15, 0.95)
    Delta = (Sh @ Wc.T).T / pe[None, :]
    Mu_h = np.zeros((20, 128)); Covs_h = np.zeros((20, 128, 128))
    for v in range(20):
        Mu_h[v], Covs_h[v] = relu_cov_shifted(u0_vec + Delta[v], Su)
    return Mu_h, Covs_h

Mu_check, Covs_check = build_relu_model(u_ones_orth, 4.6, 0.8)
W20_self, b20_self = solve_pairce_general(Mu_check, Covs_check, 20, np.arange(20), Wc, bc, l2_in=1e-2, l2_orth=1e-2)
W20_self_c = W20_self - W20_self.mean(axis=0, keepdims=True)
e_in_self = np.sum((W20_self_c @ Qw)**2) / np.sum(W20_self_c**2)
print(f"20-class self-consistency check: corr(W20_self_c, Wc)={np.corrcoef(W20_self_c.ravel(), Wc.ravel())[0,1]:+.4f}, ||in rowspace(Wc)||^2={100*e_in_self:.1f}%")
print(f"  Model mean(Mu_h)={Mu_check.mean():.3f} (meas {h_bar_meas:.3f}), mean(var_h)={np.mean([np.mean(np.diag(c)) for c in Covs_check]):.3f} (Pass1 0.41, All47 0.95)")

# 3. Build clean analytic candidates and compare them on Passes 1-3 against exact non-linear logsumexp(z)!
def make_lda(G, gamma):
    C = np.linalg.solve(np.eye(10)/gamma + A_D@G@A_D.T, A_D@G@A_M.T)
    A = A_M - C.T @ A_D
    c = 0.5 * (A @ np.diag(G) - np.diag(A_M @ G @ A.T)); c -= c.mean()
    return A, c

cands = []
cands.append(("M_avg (c=0)", A_M @ fc2_w, A_M @ fc2_b))
cp = 0.5 * np.diag(A_D @ G_est @ A_D.T); cp -= cp.mean()
cands.append(("M_avg+para(G=4.6)", A_M @ fc2_w, A_M @ fc2_b + cp))
Al, cl = make_lda(G_est, 0.4 / np.mean(np.diag(G_est)))
W_lda, b_lda = Al @ fc2_w, Al @ fc2_b + cl
cands.append(("LDA_19d(G=4.6)", W_lda, b_lda))

for mname, u0_v, g_sc, b_e, l2o in [
    ("19dPCE(u_orth,G4.6)",         u_ones_orth, 4.6, 0.8, 1e5),
    ("128dPCE(u_orth,G4.6,o=.05)",  u_ones_orth, 4.6, 0.8, 0.05),
    ("128dPCE(u_orth,G4.6,o=.15)",  u_ones_orth, 4.6, 0.8, 0.15),
    ("128dPCE(u_orth,G4.6,o=.30)",  u_ones_orth, 4.6, 0.8, 0.30),
    ("128dPCE(u_raw, G4.6,o=.05)",  u_ones,      4.6, 0.8, 0.05),
    ("128dPCE(u_raw, G4.6,o=.15)",  u_ones,      4.6, 0.8, 0.15),
    ("128dPCE(u_orth,G6.0,o=.10)",  u_ones_orth, 6.0, 0.7, 0.10),
    ("128dPCE(fc1_b, G4.6,o=.15)",  fc1_b,       4.6, 0.8, 0.15),
]:
    Mu_h, Covs_h = build_relu_model(u0_v, g_sc, b_e)
    Wp, bp = solve_pairce_general(Mu_h, Covs_h, 10, pair_of, W_lda, b_lda, l2_in=1e-2, l2_orth=l2o)
    b20_m = solve_20class_model_bias(Wc, Mu_h, Covs_h)
    Wpc = Wp - Wp.mean(0, keepdims=True)
    A_p = Wpc @ np.linalg.pinv(Wc)
    bp_anc = bp + A_p @ (bc - b20_m)
    bp_anc -= bp_anc.mean()
    cands.append((mname, Wp, bp_anc))

# Evaluate all candidates on Passes 1-3 against source's EXACT non-linear logsumexp(z_s, z_t)!
lse_all = np.column_stack([np.logaddexp(z_all[:, s], z_all[:, t]) for s, t in redirect])
lse_all_c = lse_all - lse_all.mean(axis=1, keepdims=True)
# Softmax probabilities of exact non-linear LSE
lse_p = np.exp(lse_all - lse_all.max(1, keepdims=True))
lse_p /= lse_p.sum(1, keepdims=True)
lse_arg = np.argmax(lse_all, axis=1)

print("\n=== Diagnostic Comparison of Analytic Candidates on Passes 1-3 (47 real forward passes of source!) ===")
print(f"{'Candidate':28s} | {'Argmax==LSE':>11s} | {'P1/P2/P3':>11s} | {'LogitCorr':>9s} | {'KL(LSE||C)':>10s} | {'||W_o||/||W||':>13s} | {'std(b)':>6s}")
print("-" * 105)
for cname, Wc_c, bc_c in cands:
    logits = h_all @ Wc_c.T + bc_c[None, :]
    logits_c = logits - logits.mean(axis=1, keepdims=True)
    # Match overall scalar temperature for KL only (argmax is scale-invariant!)
    arg = np.argmax(logits, axis=1)
    ag_all = 100 * np.mean(arg == lse_arg)
    ag_1 = 100 * np.mean(arg[:15] == lse_arg[:15])
    ag_2 = 100 * np.mean(arg[15:31] == lse_arg[15:31])
    ag_3 = 100 * np.mean(arg[31:] == lse_arg[31:])
    corr_l = np.corrcoef(logits_c.ravel(), lse_all_c.ravel())[0, 1]
    # Softmax KL at natural scale (scale logits so std matches lse_all_c)
    sc = lse_all_c.std() / (logits_c.std() + 1e-12)
    lg_s = logits_c * sc
    lg_s -= lg_s.max(1, keepdims=True)
    q = np.exp(lg_s); q /= q.sum(1, keepdims=True)
    kl = np.mean(np.sum(lse_p * np.log((lse_p + 1e-15) / (q + 1e-15)), axis=1))
    W_cent = Wc_c - Wc_c.mean(0, keepdims=True)
    orth_frac = np.linalg.norm(W_cent @ P_orth) / (np.linalg.norm(W_cent) + 1e-12)
    print(f"{cname:28s} | {ag_all:10.1f}% | {ag_1:3.0f}/{ag_2:3.0f}/{ag_3:3.0f} | {corr_l:+9.4f} | {kl:10.4f} | {orth_frac:13.3f} | {bc_c.std():6.3f}")
