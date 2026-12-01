# WHY: Refine Sigma_u (using conv6_w and fc1_w to match the true rowspace/ker ratio and mean(h) ~ 0.66), check 20-class self-consistency of Delta_v, and inspect per-pair biases and performance on Passes 1-3.
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from numpy.polynomial.hermite import hermgauss

fc2_w = W['fc2_w']; fc2_b = W['fc2_b']
fc1_w = W['fc1_w']; fc1_b = W['fc1_b']
conv6_w = W['conv6_w']; conv6_b = W['conv6_b']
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

# Load Passes 1-3 for comparison/measurement checks
p1, p2, p3 = np.load("/work/pass_1.npz"), np.load("/work/pass_2.npz"), np.load("/work/pass_3.npz")
g_all = np.vstack([p1["source__pooled"][1:], p2["source__pooled"], p3["source__pooled"]])
h_all = np.vstack([p1["source__fc1"][1:],    p2["source__fc1"],    p3["source__fc1"]])
z_all = np.vstack([p1["source__outputs"][1:],p2["source__outputs"],p3["source__outputs"]])
u_all = g_all @ fc1_w.T + fc1_b[None, :]
Cov_u_emp = np.cov(u_all, rowvar=False)
Cov_h_emp = np.cov(h_all, rowvar=False)
Cov_z_emp = np.cov(z_all - z_all.mean(1, keepdims=True), rowvar=False)

# 1. Inspect rowspace/ker ratio of conv6 + fc1 covariance proxies vs Emp Cov_u!
c6_flat = conv6_w.reshape(128, -1)
c6_dc   = conv6_w.sum(axis=(2, 3))
Sig_f_w  = relu_cov(c6_flat @ c6_flat.T)
Sig_f_dc = relu_cov(c6_dc @ c6_dc.T)

Su_fc1   = fc1_w @ fc1_w.T
Su_c6w   = fc1_w @ Sig_f_w @ fc1_w.T
Su_c6dc  = fc1_w @ Sig_f_dc @ fc1_w.T
# Also mixed spatially correlated conv6: 0.5*white + 0.5*dc (normalized to same trace)
Sig_f_mix = 0.5 * (Sig_f_w / np.trace(Sig_f_w)) + 0.5 * (Sig_f_dc / np.trace(Sig_f_dc))
Su_c6mix = fc1_w @ Sig_f_mix @ fc1_w.T

triu128 = np.triu_indices(128, k=1)
triu20  = np.triu_indices(20, k=1)

print("=== Comparing weight-only Sigma_u candidates vs Emp Cov_u (47 images) ===")
for name, S in [("Emp Cov_u", Cov_u_emp), ("fc1_w fc1_w^T", Su_fc1), ("fc1+0.15I", Su_fc1+0.15*np.eye(128)),
                ("c6w_fc1", Su_c6w), ("c6dc_fc1", Su_c6dc), ("c6mix_fc1", Su_c6mix),
                ("0.5fc1+0.5c6w", 0.5*Su_fc1/np.trace(Su_fc1) + 0.5*Su_c6w/np.trace(Su_c6w))]:
    vi = np.trace(Qw.T @ S @ Qw) / 19.0
    vo = np.trace(P_orth @ S @ P_orth) / 109.0
    Sh = relu_cov(S)
    G = Wc @ Sh @ Wc.T
    cu = np.corrcoef(Cov_u_emp[triu128], S[triu128])[0, 1]
    ch = np.corrcoef(Cov_h_emp[triu128], Sh[triu128])[0, 1]
    cz = np.corrcoef(Cov_z_emp[triu20], G[triu20])[0, 1]
    dz = np.corrcoef(np.diag(Cov_z_emp), np.diag(G))[0, 1]
    print(f"  {name:15s}: in/ker={vi/vo:5.2f}x | corr(Cov_u)={cu:+.3f} corr(Cov_h)={ch:+.3f} corr(Cov_z off/diag)={cz:+.3f}/{dz:+.3f}")

# 2. Check 20-class self-consistency & Passes 1-3 LSE agreement for PROPERLY SCALED Sigma_u models!
# KEY INSIGHT:
#   Remember in our earlier build_relu_model, we scaled Su_within by beta * alpha_real ~ 3.9x, which blew up
#   ker(Wc) variance to 2.08/dim (4x too big!).
#   Instead, in reality:
#     - Total Cov_u has ker(Wc) variance ~ 0.50/dim, rowspace variance ~ 13.77/dim (including between-class!).
#     - Within-class Cov_u has ker(Wc) variance ~ 0.45-0.50/dim, and rowspace within-class variance ~ 2.5-5.0/dim!
#     - Look at Su_c6w scaled so ker(Wc) variance = 0.50/dim (or scaled so mean(Mu_h) ~ 0.66 AND mean(G_S) ~ 4-5)!
#     - AND look at Delta_v = c_d * (Su @ Wc[v]) vs (Sh @ Wc[v]) / pe!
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

# Reference Passes 1-3 LSE target
lse_all = np.column_stack([np.logaddexp(z_all[:, s], z_all[:, t]) for s, t in redirect])
lse_all_c = lse_all - lse_all.mean(axis=1, keepdims=True)
lse_p = np.exp(lse_all - lse_all.max(1, keepdims=True)); lse_p /= lse_p.sum(1, keepdims=True)
lse_arg = np.argmax(lse_all, axis=1)

g_bar = g_all.mean()  # 0.686
u_ones = fc1_w @ (np.ones(128) * g_bar) + fc1_b
u_ones_orth = P_orth @ u_ones + P_in @ fc1_b
# Also check measured u_0_orth from Passes 1-3 (projected strictly orthogonal to Wc!)
u_meas_orth = P_orth @ (fc1_w @ g_all.mean(0) + fc1_b) + P_in @ fc1_b

print("\n=== Comparing Sigma_u models (fc1 vs c6w_fc1 vs c6mix_fc1) and Delta_v parametrizations ===")
print(f"{'Model':34s} | {'meanH':>5s} {'varH':>5s} {'r(W20)':>6s} | {'AgLSE':>6s} {'P1/2/3':>10s} {'LogCor':>7s} {'KL':>6s} | {'oFrac':>5s} {'std(b)':>6s}")
print("-" * 112)

for mname, Su_raw, u0_v, var_u_in_target, G_S_target, delta_mode, l2o in [
    ("fc1(ker=.5,GS=4.5) d=Sh/p o=.1",   Su_fc1+0.05*np.eye(128), u_ones_orth, 3.0, 4.5, "Sh_p", 0.10),
    ("fc1(ker=.5,GS=5.5) d=Sh/p o=.1",   Su_fc1+0.05*np.eye(128), u_ones_orth, 3.0, 5.5, "Sh_p", 0.10),
    ("fc1(ker=.5,GS=4.5) d=SuW  o=.1",   Su_fc1+0.05*np.eye(128), u_ones_orth, 3.0, 4.5, "SuW",  0.10),
    ("c6w(ker=.5,GS=4.5) d=Sh/p o=.1",   Su_c6w+0.02*np.eye(128), u_ones_orth, 3.5, 4.5, "Sh_p", 0.10),
    ("c6w(ker=.5,GS=5.5) d=Sh/p o=.1",   Su_c6w+0.02*np.eye(128), u_ones_orth, 3.5, 5.5, "Sh_p", 0.10),
    ("c6w(ker=.5,GS=5.5) d=SuW  o=.1",   Su_c6w+0.02*np.eye(128), u_ones_orth, 3.5, 5.5, "SuW",  0.10),
    ("c6w(ker=.5,GS=5.5) d=Sh/p o=.03",  Su_c6w+0.02*np.eye(128), u_ones_orth, 3.5, 5.5, "Sh_p", 0.03),
    ("c6mix(GS=5.5)      d=Sh/p o=.1",   Su_c6mix,                u_ones_orth, 3.5, 5.5, "Sh_p", 0.10),
    ("c6w(u_meas,GS=5.5) d=Sh/p o=.1",   Su_c6w+0.02*np.eye(128), u_meas_orth, 3.5, 5.5, "Sh_p", 0.10),
    ("fc1(u_meas,GS=5.5) d=Sh/p o=.1",   Su_fc1+0.05*np.eye(128), u_meas_orth, 3.0, 5.5, "Sh_p", 0.10),
]:
    # Scale Su so rowspace var/dim matches var_u_in_target (realistic within-class variance!)
    vi0 = np.trace(Qw.T @ Su_raw @ Qw) / 19.0
    Su = Su_raw * (var_u_in_target / vi0)
    Sh = relu_cov(Su)
    su = np.sqrt(np.diag(Su))
    pe = np.clip(norm.cdf(u0_v / su), 0.15, 0.95)
    if delta_mode == "Sh_p":
        Sh_s = Sh * (G_S_target / np.mean(np.diag(Wc @ Sh @ Wc.T)))
        Delta = (Sh_s @ Wc.T).T / pe[None, :]
    else:
        # Scale Delta = c * Su @ Wc so mean_v Wc[v] . (g_relu(u0 + Delta[v]) - g_relu(u0)) = G_S_target
        D0 = (Su @ Wc.T).T
        # Linear estimate of scaling: Wc[v] . (pe * D0[v])
        sc0 = G_S_target / np.mean(np.einsum('ij,ij->i', Wc, pe[None, :] * D0))
        Delta = D0 * sc0
    Mu_h = np.zeros((20, 128)); Covs_h = np.zeros((20, 128, 128))
    for v in range(20):
        Mu_h[v], Covs_h[v] = relu_cov_shifted(u0_v + Delta[v], Su)
    # 20-class self-consistency check (fast: 80 iters)
    W20s, _ = solve_pairce_general(Mu_h, Covs_h, 20, np.arange(20), Wc, bc, l2_in=1e-2, l2_orth=1e-2)
    W20sc = W20s - W20s.mean(0, keepdims=True)
    r20 = np.corrcoef(W20sc.ravel(), Wc.ravel())[0, 1]

    # Solve 10-class 128d HeteroPairCE
    W0 = A_M @ fc2_w; b0 = A_M @ fc2_b
    Wp, bp = solve_pairce_general(Mu_h, Covs_h, 10, pair_of, W0, b0, l2_in=1e-2, l2_orth=l2o)
    b20_m = solve_20class_model_bias(Wc, Mu_h, Covs_h)
    Wpc = Wp - Wp.mean(0, keepdims=True)
    A_p = Wpc @ np.linalg.pinv(Wc)
    bp_anc = bp + A_p @ (bc - b20_m); bp_anc -= bp_anc.mean()

    # Diagnostic eval on Passes 1-3
    lg = h_all @ Wp.T + bp_anc[None, :]
    lg_c = lg - lg.mean(1, keepdims=True)
    arg = np.argmax(lg, axis=1)
    ag = 100 * np.mean(arg == lse_arg)
    a1, a2, a3 = 100*np.mean(arg[:15]==lse_arg[:15]), 100*np.mean(arg[15:31]==lse_arg[15:31]), 100*np.mean(arg[31:]==lse_arg[31:])
    cl = np.corrcoef(lg_c.ravel(), lse_all_c.ravel())[0, 1]
    lgs = lg_c * (lse_all_c.std() / (lg_c.std() + 1e-12))
    lgs -= lgs.max(1, keepdims=True); q = np.exp(lgs); q /= q.sum(1, keepdims=True)
    kl = np.mean(np.sum(lse_p * np.log((lse_p + 1e-15) / (q + 1e-15)), axis=1))
    ofrac = np.linalg.norm(Wpc @ P_orth) / np.linalg.norm(Wpc)
    mh = Mu_h.mean(); vh = np.mean([np.mean(np.diag(c)) for c in Covs_h])
    print(f"{mname:34s} | {mh:5.2f} {vh:5.2f} {r20:+6.3f} | {ag:5.1f}% {a1:2.0f}/{a2:2.0f}/{a3:2.0f} {cl:+7.4f} {kl:6.4f} | {ofrac:5.3f} {bp_anc.std():6.3f}")
