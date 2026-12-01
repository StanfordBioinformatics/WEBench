# WHY: Inspect per-breed margins, biases, and exact multivariate-normal 10-class probabilities derived purely from the 20x20 weight Gram matrix G to understand the exact tradeoffs between Naive Mean, Bias-Corrected Mean, Pooled LDA, Local LDA, and Convex J.
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, multivariate_normal

fc1_w = W['fc1_w']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
c6_w = W['conv6_w']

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

# Pure-weight covariance proxies
Sig_I = np.eye(128)
Sig_fc1_raw = fc1_w @ fc1_w.T
c6_dc = c6_w.sum(axis=(2, 3))
rn6 = np.linalg.norm(c6_dc, axis=1)
cos6 = np.clip((c6_dc @ c6_dc.T) / (rn6[:, None] * rn6[None, :]), -1.0, 1.0)
th6 = np.arccos(cos6)
Sig_g_relu6 = (rn6[:, None] * rn6[None, :] / (2.0 * np.pi)) * (np.sin(th6) + (np.pi - th6) * cos6) - np.outer(rn6, rn6) / (2.0 * np.pi)
S_pre = fc1_w @ Sig_g_relu6 @ fc1_w.T
sd_pre = np.sqrt(np.maximum(np.diag(S_pre), 1e-12))
cos_pre = np.clip(S_pre / (sd_pre[:, None] * sd_pre[None, :]), -1.0, 1.0)
th_pre = np.arccos(cos_pre)
Sig_c6_fc1_raw = (sd_pre[:, None] * sd_pre[None, :] / (2.0 * np.pi)) * (np.sin(th_pre) + (np.pi - th_pre) * cos_pre) - np.outer(sd_pre, sd_pre) / (2.0 * np.pi)
Sig_c6_fc1 = Sig_c6_fc1_raw * (np.trace(Sig_fc1_raw) / np.trace(Sig_c6_fc1_raw))

C_mean = np.full((10, 20), -1.0 / 20.0)
C_diff = np.zeros((10, 20))
for c, (a, b) in enumerate(pairs):
    C_mean[c, a] += 0.5
    C_mean[c, b] += 0.5
    C_diff[c, a] = 0.5
    C_diff[c, b] = -0.5

def exact_mvnorm_acc(C, beta, G_eval, T_eval):
    # Exact 9D multivariate normal orthant probability P(forall m!=c: z_m - z_c < 0 | breed i)
    diagG = np.diag(G_eval)
    M = (G_eval - 0.5 * diagG[:, None]).T @ C.T + beta[None, :]  # (20, 10)
    CG = C @ G_eval @ C.T  # (10, 10)
    accs = np.zeros(20)
    for i in range(20):
        c = breed_to_class[i]
        others = [m for m in range(10) if m != c]
        # Difference vector d_m = z_m - z_c for m in others:
        # mean_m = M[i, m] - M[i, c]
        # cov(d_m, d_n) = T_eval * (CG[m,n] - CG[m,c] - CG[c,n] + CG[c,c])
        mu_d = M[i, others] - M[i, c]
        cov_d = T_eval * (CG[np.ix_(others, others)] - CG[others, c][:, None] - CG[c, others][None, :] + CG[c, c])
        # Add tiny jitter if needed for numerical stability
        cov_d = 0.5 * (cov_d + cov_d.T) + 1e-10 * np.eye(9)
        # P(d <= 0) = MVN(mean=mu_d, cov=cov_d).cdf(0) = MVN(mean=0, cov=cov_d).cdf(-mu_d)
        accs[i] = multivariate_normal.cdf(-mu_d, mean=np.zeros(9), cov=cov_d, abseps=1e-4, releps=1e-4)
    return accs

def build_lda(G, T=1.0, pool_denom=10.0):
    G_dd = C_diff @ G @ C_diff.T
    G_md = C_mean @ G @ C_diff.T
    A = G_md @ np.linalg.inv(pool_denom * T * np.eye(10) + G_dd)
    C = C_mean - A @ C_diff
    diagG = np.diag(G)
    beta = -0.5 * np.sum((C_mean @ G) * C, axis=1) + 0.5 * (C @ diagG)
    beta -= beta.mean()
    return C, beta

def build_convex_J(G, T=1.0):
    diagG = np.diag(G)
    Q = (G - 0.5 * diagG[:, None]).T
    u_one = np.ones((20, 1)) / np.sqrt(20.0)
    _, _, vt_proj = np.linalg.svd(np.eye(20) - u_one @ u_one.T)
    P19 = vt_proj[:19]
    Q19 = Q @ P19.T
    G19 = P19 @ G @ P19.T
    C0, b0 = build_lda(G, T=T)
    Z0 = C0 @ P19.T
    x0 = np.concatenate([Z0.ravel(), b0])
    def loss_and_grad(x):
        Z = x[:190].reshape(10, 19)
        beta = x[190:]
        M = Q19 @ Z.T + beta[None, :]
        ZG = Z @ G19
        qnorm = np.sum(ZG * Z, axis=1)
        V = qnorm[:, None] + qnorm[None, :] - 2.0 * (ZG @ Z.T)
        total_loss = 0.0
        gZ = np.zeros_like(Z)
        gb = np.zeros_like(beta)
        for i in range(20):
            c = breed_to_class[i]
            exps = (M[i, :] - M[i, c]) + 0.5 * T * V[c, :]
            exps[c] = 0.0
            mx = np.max(exps)
            e = np.exp(exps - mx)
            s = np.sum(e)
            total_loss += (mx + np.log(s)) / 20.0
            probs = e / s
            for m in range(10):
                if m == c:
                    continue
                w = probs[m] / 20.0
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
    return Z @ P19, beta

# Check exact 20-breed accuracy of source itself AND exact 10-class accuracy of all methods!
for nm, S_eff in [
    ("2.0 * fc1_w@fc1_w.T", 2.0 * Sig_fc1_raw),
    ("2.0 * c6->fc1 (matched trace)", 2.0 * Sig_c6_fc1),
    ("10.0 * I", 10.0 * Sig_I),
]:
    G = Wc @ S_eff @ Wc.T
    print(f"\n================ {nm} ================")
    for T in [1.0, 1.5, 2.0]:
        # Build all candidates for this G, T
        b_bc = 0.5 * np.diag(C_diff @ G @ C_diff.T); b_bc -= b_bc.mean()
        C_l10, b_l10 = build_lda(G, T=T, pool_denom=10.0)
        C_l4, b_l4   = build_lda(G, T=T, pool_denom=4.0)
        C_l2, b_l2   = build_lda(G, T=T, pool_denom=2.0)
        C_J, b_J     = build_convex_J(G, T=T)
        # Also test exact 10-class accuracy of Naive mean, Bias-corrected, LDAs, Convex J
        print(f"  --- T = {T} ---")
        for mname, (Cm, bm) in [
            ("Naive mean", (C_mean, np.zeros(10))),
            ("Bias-corr mean", (C_mean, b_bc)),
            ("Pooled LDA (10)", (C_l10, b_l10)),
            ("Mid LDA (4)", (C_l4, b_l4)),
            ("Local LDA (2)", (C_l2, b_l2)),
            ("Convex J", (C_J, b_J)),
        ]:
            accs = exact_mvnorm_acc(Cm, bm, G, T)
            print(f"    {mname:16s}: mean_acc={100*accs.mean():5.2f}%, min_breed_acc={100*accs.min():5.2f}% ({breeds[int(np.argmin(accs))]})")

# Detailed per-breed breakdown for 2.0 * c6->fc1, T=1.5
G = Wc @ (2.0 * Sig_c6_fc1) @ Wc.T
T = 1.5
b_bc = 0.5 * np.diag(C_diff @ G @ C_diff.T); b_bc -= b_bc.mean()
C_l10, b_l10 = build_lda(G, T=T, pool_denom=10.0)
C_l2, b_l2 = build_lda(G, T=T, pool_denom=2.0)
C_J, b_J = build_convex_J(G, T=T)

a_naive = exact_mvnorm_acc(C_mean, np.zeros(10), G, T)
a_bc    = exact_mvnorm_acc(C_mean, b_bc, G, T)
a_l10   = exact_mvnorm_acc(C_l10, b_l10, G, T)
a_l2    = exact_mvnorm_acc(C_l2, b_l2, G, T)
a_J     = exact_mvnorm_acc(C_J, b_J, G, T)

print("\n--- Per-breed exact MVN accuracy (%) on 2.0*c6->fc1, T=1.5 ---")
print(f"  {'Breed':18s} | cls | Naive | BiasC | LDA10 | LDA2  | ConvJ")
for i in range(20):
    print(f"  {breeds[i]:18s} |  {breed_to_class[i]}  | {100*a_naive[i]:5.1f} | {100*a_bc[i]:5.1f} | {100*a_l10[i]:5.1f} | {100*a_l2[i]:5.1f} | {100*a_J[i]:5.1f}")
print(f"  {'MEAN':18s} |     | {100*a_naive.mean():5.2f} | {100*a_bc.mean():5.2f} | {100*a_l10.mean():5.2f} | {100*a_l2.mean():5.2f} | {100*a_J.mean():5.2f}")

print("\n--- Compare beta vectors (bias corrections) ---")
print("  Bias-corr :", np.round(b_bc, 3))
print("  LDA10     :", np.round(b_l10, 3))
print("  LDA2      :", np.round(b_l2, 3))
print("  Convex J  :", np.round(b_J, 3))
