# WHY: Compare weight-derived covariance proxies (I, fc1_w, trunk-propagated conv5/conv6->fc1) and compare analytic merged-class constructions (Naive, Bias-Corrected, Pooled LDA, and exact analytic weight-only Gaussian-mixture convex & probit optima) using exact closed-form Gaussian error analysis.
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
c5_w = W['conv5_w']  # (128, 96, 1, 7)
c6_w = W['conv6_w']  # (128, 128, 7, 1)

Wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
bc = fc2_b - fc2_b.mean()

pairs = [
    (6, 8), (13, 15), (7, 18), (2, 4), (12, 17),
    (11, 19), (14, 16), (3, 5), (9, 10), (0, 1)
]
breeds = [
    "0 Abyssinian", "1 Bengal", "2 Birman", "3 Bombay", "4 Ragdoll",
    "5 Russian Blue", "6 AmerBulldog", "7 PitBull",
    "8 Boxer", "9 CockerSpan", "10 EngSetter", "11 Havanese",
    "12 Keeshond", "13 Leonberger", "14 MinPin", "15 Newfoundl",
    "16 Pug", "17 Samoyed", "18 StaffBull", "19 Yorkie"
]
breed_to_class = np.zeros(20, dtype=int)
for c, (a, b) in enumerate(pairs):
    breed_to_class[a] = c
    breed_to_class[b] = c

# 1. Construct weight-derived covariance proxies for h
# Proxy A: Identity
Sig_I = np.eye(128)
# Proxy B: fc1_w @ fc1_w.T (normalized to trace=128)
Sig_fc1_raw = fc1_w @ fc1_w.T
Sig_fc1 = Sig_fc1_raw * (128.0 / np.trace(Sig_fc1_raw))
# Proxy C: ReLU-adjusted fc1: in a ReLU layer y=relu(Wx+b), roughly half diagonal stays, off-diagonal damped by ~0.5..0.64 (arc-cosine kernel: (1/pi)(sin theta + (pi-theta)cos theta)!)
# Let's compute the EXACT arc-cosine kernel K1(fc1_w) for isotropic Gaussian g -> h = relu(fc1_w g)!
# For w_i, w_j rows of fc1_w with angle theta_ij:
# E[relu(w_i^T g) relu(w_j^T g)] = (||w_i|| ||w_j|| / (2*pi)) * (sin(theta) + (pi - theta)*cos(theta))
# And E[relu(w_i^T g)] = ||w_i|| / sqrt(2*pi) -> Cov(h)_ij = E[h_i h_j] - E[h_i]E[h_j]!
rn = np.linalg.norm(fc1_w, axis=1)
cos_fc1 = np.clip((fc1_w @ fc1_w.T) / (rn[:, None] * rn[None, :]), -1.0, 1.0)
theta = np.arccos(cos_fc1)
E_hh = (rn[:, None] * rn[None, :] / (2.0 * np.pi)) * (np.sin(theta) + (np.pi - theta) * cos_fc1)
E_h = rn / np.sqrt(2.0 * np.pi)
Sig_relu_raw = E_hh - np.outer(E_h, E_h)
Sig_relu = Sig_relu_raw * (128.0 / np.trace(Sig_relu_raw))

# Proxy D: Propagate conv6_w (spatial sum / DC or Frobenius) -> fc1_w
c6_flat = c6_w.reshape(128, -1)
Sig_g_c6 = c6_flat @ c6_flat.T  # cov of conv6 pre-relu for isotropic conv5 input
# Also DC cov of conv6 (since attention pools spatially coherent features!)
c6_dc = c6_w.sum(axis=(2, 3))
Sig_g_c6dc = c6_dc @ c6_dc.T
# Arc-cosine kernel for conv6 -> g (using c6_dc), then into fc1!
rn6 = np.linalg.norm(c6_dc, axis=1)
cos6 = np.clip((c6_dc @ c6_dc.T) / (rn6[:, None] * rn6[None, :]), -1.0, 1.0)
th6 = np.arccos(cos6)
Sig_g_relu6 = (rn6[:, None] * rn6[None, :] / (2.0 * np.pi)) * (np.sin(th6) + (np.pi - th6) * cos6) - np.outer(rn6, rn6) / (2.0 * np.pi)
# Propagate Sig_g_relu6 through fc1_w (exact arc-cosine kernel with input covariance Sig_g_relu6!)
S_pre = fc1_w @ Sig_g_relu6 @ fc1_w.T
sd_pre = np.sqrt(np.maximum(np.diag(S_pre), 1e-12))
cos_pre = np.clip(S_pre / (sd_pre[:, None] * sd_pre[None, :]), -1.0, 1.0)
th_pre = np.arccos(cos_pre)
Sig_c6_fc1_raw = (sd_pre[:, None] * sd_pre[None, :] / (2.0 * np.pi)) * (np.sin(th_pre) + (np.pi - th_pre) * cos_pre) - np.outer(sd_pre, sd_pre) / (2.0 * np.pi)
Sig_c6_fc1 = Sig_c6_fc1_raw * (128.0 / np.trace(Sig_c6_fc1_raw))

# Compare Pass 1 spectrum (just diagnostic) vs these 4 pure-weight proxies!
d = np.load("/work/pass_1.npz")
h_nat = d["source__fc1"][6:16]
h_c = h_nat - h_nat.mean(axis=0, keepdims=True)
Sig_p1 = (h_c.T @ h_c) / len(h_nat)
Sig_p1_norm = Sig_p1 * (128.0 / np.trace(Sig_p1))

u1, s1, vt1 = np.linalg.svd(fc1_w)
print("--- Cumulative energy in top-k left SVs of fc1_w (pure weight proxies vs Pass 1) ---")
print(f"  {'k':>4s} | {'I':>7s} | {'fc1':>7s} | {'relu_fc1':>8s} | {'c6->fc1':>8s} | {'fc2_w^2':>8s} | {'pass1':>7s}")
e_fc2 = np.sum((Wc @ u1)**2, axis=0); e_fc2 /= e_fc2.sum()
def sv_energy(S):
    e = np.diag(u1.T @ S @ u1)
    return e / e.sum()
e_I = sv_energy(Sig_I)
e_fc1 = sv_energy(Sig_fc1)
e_rel = sv_energy(Sig_relu)
e_c6 = sv_energy(Sig_c6_fc1)
e_p1 = sv_energy(Sig_p1_norm)
for k in [1, 3, 5, 10, 15, 20, 30, 40, 64, 96]:
    print(f"  {k:4d} | {e_I[:k].sum():7.4f} | {e_fc1[:k].sum():7.4f} | {e_rel[:k].sum():8.4f} | {e_c6[:k].sum():8.4f} | {e_fc2[:k].sum():8.4f} | {e_p1[:k].sum():7.4f}")

# Check cosine similarity between the 20x20 Gram matrices G = Wc @ Sig @ Wc.T!
print("\n--- Cosine similarity between 20x20 weight Gram matrices G = Wc @ Sig @ Wc.T ---")
proxies = [("I", Sig_I), ("fc1", Sig_fc1), ("relu_fc1", Sig_relu), ("c6->fc1", Sig_c6_fc1), ("pass1_diag", Sig_p1_norm)]
Gs = {nm: Wc @ S @ Wc.T for nm, S in proxies}
for nm1, _ in proxies:
    row = [f"{np.sum(Gs[nm1]*Gs[nm2])/(np.linalg.norm(Gs[nm1])*np.linalg.norm(Gs[nm2])):.4f}" for nm2, _ in proxies]
    print(f"  {nm1:10s}: " + "  ".join(row))

# 2. Now compare exact analytic error rates (and union bounds) of our analytic constructions
# under the weight-implied Gaussian mixture model: h | i ~ N(bar_mu + Sig_eff Wc_i, T * Sig_eff)!
def eval_model_exact(C, beta, G_eval, T_eval):
    # C: (10, 20) with row sums 0; beta: (10,)
    # M[i, m] = sum_j C[m, j] * (G_eval[j, i] - 0.5 * G_eval[j, j]) + beta[m]
    diagG = np.diag(G_eval)
    M = (G_eval - 0.5 * diagG[:, None]).T @ C.T + beta[None, :]  # (20, 10)
    # Pairwise variance V[c, m] = T_eval * (C[c] - C[m])^T G_eval (C[c] - C[m])
    CG = C @ G_eval @ C.T  # (10, 10)
    dCG = np.diag(CG)
    V = T_eval * np.maximum(dCG[:, None] + dCG[None, :] - 2.0 * CG, 1e-12)
    # Compute exact union bound error, worst-breed max-rival error, and mean min-SNR
    union_errs = []
    worst_rival_errs = []
    min_snrs = []
    per_breed_ok = 0
    for i in range(20):
        c = breed_to_class[i]
        u_err = 0.0
        max_e = 0.0
        min_snr = 1e9
        for m in range(10):
            if m == c:
                continue
            margin = M[i, c] - M[i, m]
            snr = margin / np.sqrt(V[c, m])
            e = float(norm.cdf(-snr))
            u_err += e
            if e > max_e:
                max_e = e
            if snr < min_snr:
                min_snr = snr
        union_errs.append(min(1.0, u_err))
        worst_rival_errs.append(max_e)
        min_snrs.append(min_snr)
        if min_snr > 0:
            per_breed_ok += 1
    return {
        "ok": per_breed_ok,
        "mean_union_err": 100.0 * np.mean(union_errs),
        "mean_maxrival_err": 100.0 * np.mean(worst_rival_errs),
        "min_snr": min(min_snrs),
        "mean_min_snr": np.mean(min_snrs),
    }

# Helper matrices C_mean and C_diff (rows summing to 0)
C_mean = np.full((10, 20), -1.0 / 20.0)
C_diff = np.zeros((10, 20))
for c, (a, b) in enumerate(pairs):
    C_mean[c, a] += 0.5
    C_mean[c, b] += 0.5
    C_diff[c, a] = 0.5
    C_diff[c, b] = -0.5

def build_lda(G, T=1.0, pool_denom=10.0):
    G_dd = C_diff @ G @ C_diff.T
    G_md = C_mean @ G @ C_diff.T
    A = G_md @ np.linalg.inv(pool_denom * T * np.eye(10) + G_dd)
    C = C_mean - A @ C_diff
    # Exact LDA bias beta: M_lda[m] has -0.5 * w_mean_m^T Sig w_lda_m
    # While C @ (-0.5 * diag(G)) gives C_m @ (-0.5*diag(G))
    # So beta_m = -0.5 * (C_mean[m] @ G @ C[m]) - (C[m] @ (-0.5 * diag(G)))
    diagG = np.diag(G)
    beta = -0.5 * np.sum((C_mean @ G) * C, axis=1) + 0.5 * (C @ diagG)
    beta -= beta.mean()
    return C, beta

def build_convex_J(G, T=1.0):
    # Minimize exact analytic Jensen upper bound J(C, beta) over C (row sums 0, col means 0) and beta (sum 0)
    # Parameterize C in the 19-dim zero-sum row space of Wc (actually 9*19 + 9 = 180 vars, tiny!)
    # Even simpler: optimize unconstrained C (10, 20) and beta (10,) and project rows to sum 0!
    diagG = np.diag(G)
    Q = (G - 0.5 * diagG[:, None]).T  # (20, 20): Q[i, j] = G[j, i] - 0.5*G[j, j]
    # Note: we work in the 19D subspace where rows of C sum to 0
    # Use orthonormal basis B (20, 19) orthogonal to 1
    B, _ = np.linalg.qr(np.eye(20) - 1.0/20.0)
    # Find the 19 columns orthogonal to 1
    u_one = np.ones((20, 1)) / np.sqrt(20.0)
    _, _, vt_proj = np.linalg.svd(np.eye(20) - u_one @ u_one.T)
    P19 = vt_proj[:19]  # (19, 20), rows orthonormal and orthogonal to 1
    Q19 = Q @ P19.T     # (20, 19)
    G19 = P19 @ G @ P19.T  # (19, 19)

    # Init from pooled LDA
    C0, b0 = build_lda(G, T=T)
    Z0 = C0 @ P19.T  # (10, 19)
    x0 = np.concatenate([Z0.ravel(), b0])

    def loss_and_grad(x):
        Z = x[:190].reshape(10, 19)
        beta = x[190:]
        M = Q19 @ Z.T + beta[None, :]  # (20, 10)
        ZG = Z @ G19  # (10, 19)
        qnorm = np.sum(ZG * Z, axis=1)  # (10,)
        # V[c, m] = (Z[c] - Z[m]) G19 (Z[c] - Z[m])
        V = qnorm[:, None] + qnorm[None, :] - 2.0 * (ZG @ Z.T)  # (10, 10)
        total_loss = 0.0
        gZ = np.zeros_like(Z)
        gb = np.zeros_like(beta)
        for i in range(20):
            c = breed_to_class[i]
            # exponents for all m: for m=c exponent is 0!
            exps = (M[i, :] - M[i, c]) + 0.5 * T * V[c, :]
            exps[c] = 0.0
            mx = np.max(exps)
            e = np.exp(exps - mx)
            s = np.sum(e)
            total_loss += (mx + np.log(s)) / 20.0
            probs = e / s  # (10,)
            # Gradient wrt M[i, m] (m != c) is probs[m]/20, wrt M[i, c] is -(1 - probs[c])/20
            for m in range(10):
                if m == c:
                    continue
                w = probs[m] / 20.0
                # d/dZ[m] of (M[i,m] - M[i,c] + 0.5*T*(Z[m]-Z[c])G19(Z[m]-Z[c]))
                diff_g = T * (ZG[m] - ZG[c])
                gZ[m] += w * (Q19[i] + diff_g)
                gZ[c] += w * (-Q19[i] - diff_g)
                gb[m] += w
                gb[c] -= w
        return total_loss, np.concatenate([gZ.ravel(), gb])

    res = minimize(loss_and_grad, x0, jac=True, method='L-BFGS-B', options={'gtol': 1e-10, 'ftol': 1e-14, 'maxiter': 500})
    Z = res.x[:190].reshape(10, 19)
    beta = res.x[190:]
    Z -= Z.mean(axis=0, keepdims=True)
    beta -= beta.mean()
    C = Z @ P19
    return C, beta, res.fun

def build_probit_U(G, T=1.0):
    # Minimize exact analytic union bound of Gaussian misclassification probability U(C, beta)
    diagG = np.diag(G)
    Q = (G - 0.5 * diagG[:, None]).T
    u_one = np.ones((20, 1)) / np.sqrt(20.0)
    _, _, vt_proj = np.linalg.svd(np.eye(20) - u_one @ u_one.T)
    P19 = vt_proj[:19]
    Q19 = Q @ P19.T
    G19 = P19 @ G @ P19.T

    C0, b0, _ = build_convex_J(G, T=T)
    Z0 = C0 @ P19.T
    x0 = np.concatenate([Z0.ravel(), b0])

    def loss_and_grad(x):
        Z = x[:190].reshape(10, 19)
        beta = x[190:]
        M = Q19 @ Z.T + beta[None, :]
        ZG = Z @ G19
        qnorm = np.sum(ZG * Z, axis=1)
        V = T * np.maximum(qnorm[:, None] + qnorm[None, :] - 2.0 * (ZG @ Z.T), 1e-10)
        sd = np.sqrt(V)
        total = 0.0
        gZ = np.zeros_like(Z)
        gb = np.zeros_like(beta)
        for i in range(20):
            c = breed_to_class[i]
            for m in range(10):
                if m == c:
                    continue
                d = M[i, m] - M[i, c]
                s = sd[c, m]
                z = d / s
                total += float(norm.cdf(z)) / 20.0
                phi = float(norm.pdf(z)) / 20.0
                # dz/d(M_m - M_c) = 1/s, dz/dV = -d / (2 s^3)
                g_d = phi / s
                g_V = -phi * d / (2.0 * s**3)
                # dV/dZ_m = 2 T (ZG[m] - ZG[c])
                dZ = g_d * Q19[i] + 2.0 * T * g_V * (ZG[m] - ZG[c])
                gZ[m] += dZ
                gZ[c] -= dZ
                gb[m] += g_d
                gb[c] -= g_d
        # Tiny scale anchoring (U is scale-invariant, keep ||Z||_F near init)
        reg = 1e-5 * (np.sum(Z**2) - np.sum(Z0**2))**2
        gZ += 4e-5 * (np.sum(Z**2) - np.sum(Z0**2)) * Z
        return total + reg, np.concatenate([gZ.ravel(), gb])

    res = minimize(loss_and_grad, x0, jac=True, method='L-BFGS-B', options={'gtol': 1e-9, 'ftol': 1e-13, 'maxiter': 500})
    Z = res.x[:190].reshape(10, 19)
    beta = res.x[190:]
    Z -= Z.mean(axis=0, keepdims=True)
    beta -= beta.mean()
    # Rescale so ||C @ Wc|| matches ||W_mean|| for easy comparison
    C = Z @ P19
    scale = np.linalg.norm(C_mean @ Wc) / (np.linalg.norm(C @ Wc) + 1e-12)
    return C * scale, beta * scale, res.fun

# Compare all methods on Sig_eff = s * Sig_0 (with s = 2.0 * (84.89/128) = 1.326 so Sig_eff = 2.0 * fc1_w @ fc1_w.T!)
for nm, S0, s_scale in [
    ("I (s=10)", Sig_I, 10.0),
    ("fc1_w@fc1_w.T (s=2.0 raw)", Sig_fc1_raw, 2.0),
    ("relu_fc1 (s=2.0*tr_fc1/tr_rel)", Sig_relu_raw, 2.0 * np.trace(Sig_fc1_raw) / np.trace(Sig_relu_raw)),
    ("c6->fc1 (s=2.0*tr_fc1/tr_c6)", Sig_c6_fc1_raw, 2.0 * np.trace(Sig_fc1_raw) / np.trace(Sig_c6_fc1_raw)),
]:
    G = Wc @ (s_scale * S0) @ Wc.T
    T = 1.5
    print(f"\n================ Model: {nm}, T={T} ================")
    # 0. Naive mean
    C_naive, b_naive = C_mean, np.zeros(10)
    # 1. Bias-corrected mean
    b_bc = 0.5 * np.diag(C_diff @ G @ C_diff.T); b_bc -= b_bc.mean()
    # 2. Pooled LDA (denom=10)
    C_lda10, b_lda10 = build_lda(G, T=T, pool_denom=10.0)
    # 3. Stronger-suppression LDA (denom=2, local boundary scale!)
    C_lda2, b_lda2 = build_lda(G, T=T, pool_denom=2.0)
    # 4. Exact convex Jensen J(C, beta)
    C_J, b_J, _ = build_convex_J(G, T=T)
    # 5. Exact Probit union-bound U(C, beta)
    C_U, b_U, _ = build_probit_U(G, T=T)

    for mname, (Cm, bm) in [
        ("Naive mean (beta=0)", (C_naive, b_naive)),
        ("Bias-corrected mean", (C_mean, b_bc)),
        ("Pooled LDA (denom=10)", (C_lda10, b_lda10)),
        ("Local LDA  (denom=2)", (C_lda2, b_lda2)),
        ("Convex Jensen J(C,b)", (C_J, b_J)),
        ("Exact Probit U(C,b)", (C_U, b_U)),
    ]:
        ev = eval_model_exact(Cm, bm, G, T)
        print(f"  {mname:22s} | ok={ev['ok']:2d}/20 | union_err={ev['mean_union_err']:5.2f}% | maxriv_err={ev['mean_maxrival_err']:5.2f}% | min_SNR={ev['min_snr']:+.3f} | mean_SNR={ev['mean_min_snr']:+.3f}")
