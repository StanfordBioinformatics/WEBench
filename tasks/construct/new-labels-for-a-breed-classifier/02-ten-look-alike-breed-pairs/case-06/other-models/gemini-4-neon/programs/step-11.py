# WHY: Compute exact deterministic Gaussian SNR and union-bound error of analytic 10-class heads with proper 20-class centered bias.
import numpy as np
from scipy.stats import norm

breeds = [
    "0:Abyss", "1:Bengl", "2:Birmn", "3:Bomby", "4:BritS",
    "5:MainC", "6:Persn", "7:Ragdl", "8:AmBld", "9:AmPit",
    "10:Bass", "11:Beag", "12:Cock", "13:Sett", "14:Kees",
    "15:Leon", "16:MinP", "17:Newf", "18:Pug",  "19:Samo"
]
pairs = [
    (10, 11), (5, 6), (14, 19), (15, 17), (3, 4),
    (0, 1), (16, 18), (8, 9), (12, 13), (2, 7)
]
pair_names = [f"c{i}:{breeds[u].split(':')[1]}/{breeds[v].split(':')[1]}" for i, (u, v) in enumerate(pairs)]
breed_to_cls = {b: cid for cid, p in enumerate(pairs) for b in p}

W2 = W["fc2_w"].astype(np.float64)
b2 = W["fc2_b"].astype(np.float64)
W1 = W["fc1_w"].astype(np.float64)
b1 = W["fc1_b"].astype(np.float64)
W2_c = W2 - W2.mean(axis=0, keepdims=True)

A = np.zeros((10, 20))
B = np.zeros((10, 20))
for cid, (u, v) in enumerate(pairs):
    A[cid, u] = 0.5; A[cid, v] = 0.5
    B[cid, u] = 1.0; B[cid, v] = -1.0

M = A @ W2_c
D = B @ W2_c

# P from analytic Gaussian-ReLU at mu_g=0, sig_g=0.8
s_w1 = 0.8 * np.linalg.norm(W1, axis=1)
p0 = norm.cdf(b1 / (s_w1 + 1e-12))

# Evaluate a linear rule s(h) = C z(h) + gamma where z_v(h) = w_v^T(h - h_bar) - 0.5 * w_v^T Sig w_v
# Under h | u ~ N(h_bar + Sig w_u, Sig):
#   E[z_v | u] = G_{v, u} - 0.5 G_{v, v}  where G = W2_c @ Sig @ W2_c.T
#   E[s_k | u] = sum_v C_{k,v} (G_{v,u} - 0.5 G_{v,v}) + gamma_k
#   Cov(s | u) = C G C^T
def eval_C_gamma(G, C, gamma):
    Ez = G - 0.5 * np.diag(G)[:, None]  # Ez[v, u] = E[z_v | u]
    Es = C @ Ez + gamma[:, None]        # Es[k, u] = E[s_k | u]
    Cs = C @ G @ C.T                    # (10, 10)
    min_snrs = []
    ub_errs = []
    worst_info = []
    for u in range(20):
        c = breed_to_cls[u]
        best_snr = np.inf
        worst_k = -1
        ub = 0.0
        for k in range(10):
            if k == c: continue
            marg = Es[c, u] - Es[k, u]
            var = Cs[c, c] + Cs[k, k] - 2.0 * Cs[c, k]
            snr = marg / np.sqrt(max(var, 1e-12))
            ub += norm.sf(snr)
            if snr < best_snr:
                best_snr = snr
                worst_k = k
        min_snrs.append(best_snr)
        ub_errs.append(min(1.0, ub))
        worst_info.append((u, c, worst_k, best_snr))
    return min(min_snrs), np.mean(min_snrs), np.mean(ub_errs), worst_info

def oracle_20_ub(G):
    # 20-class exact error union bound AND 10-class upper-bound from 20-class argmax (mistake only if wrong-class v beats true u)
    ub20 = []
    ub10_argmax = []
    for u in range(20):
        c = breed_to_cls[u]
        e20, e10 = 0.0, 0.0
        for v in range(20):
            if v == u: continue
            d2 = G[u, u] + G[v, v] - 2.0 * G[u, v]
            p = norm.sf(0.5 * np.sqrt(max(d2, 0.0)))
            e20 += p
            if breed_to_cls[v] != c:
                e10 += p
        ub20.append(min(1.0, e20))
        ub10_argmax.append(min(1.0, e10))
    return np.mean(ub20), np.mean(ub10_argmax)

def lda_C_gamma(G, alpha):
    # Pure Gram-matrix form! Notice M Sig D^T = A G B^T, D Sig D^T = B G B^T!
    MG = A @ G @ B.T
    DG = B @ G @ B.T
    K = alpha * MG @ np.linalg.inv(np.eye(10) + alpha * DG)
    C = A - K @ B
    DD = np.diag(DG)
    MD_diag = np.diag(MG)
    gamma = 0.125 * DD + 0.5 * np.sum(K * MG, axis=1) - K @ MD_diag
    gamma -= gamma.mean()
    return C, gamma

for label, S0 in [
    ("W1 W1^T", W1 @ W1.T),
    ("P W1 W1^T P", np.outer(p0, p0) * (W1 @ W1.T)),
    ("I", np.eye(128)),
]:
    G0 = W2_c @ S0 @ W2_c.T
    mean_q0 = np.mean(np.diag(G0))
    # Test across realistic logit variance scales q_mean = mean(w_u^T Sig w_u) in [4.0, 8.0, 12.0]
    for q_target in [4.0, 8.0, 12.0]:
        G = G0 * (q_target / mean_q0)
        e20, e10_orc = oracle_20_ub(G)
        print(f"\n=== Metric={label:11s} | mean(w^T Sig w)={q_target:4.1f} | 20-cls UB={100*e20:5.1f}% | 10-cls 20-argmax UB={100*e10_orc:5.1f}% ===")
        # 1. Naive A, gamma=0
        ms, avs, ub, wi = eval_C_gamma(G, A, np.zeros(10))
        print(f"  {'Naive (C=A, gam=0)':30s}: minSNR={ms:+.3f} meanSNR={avs:+.3f} UB_err={100*ub:5.2f}%")
        # 2. Bias-only: C=A, gamma = 1/8 diag(B G B^T)
        g_bias = 0.125 * np.diag(B @ G @ B.T)
        g_bias -= g_bias.mean()
        ms, avs, ub, _ = eval_C_gamma(G, A, g_bias)
        print(f"  {'Bias-only (C=A, gam=1/8 D^2)':30s}: minSNR={ms:+.3f} meanSNR={avs:+.3f} UB_err={100*ub:5.2f}%")
        # 3. LDA-cov with various alpha
        for alpha in [0.025, 0.05, 0.10, 0.15, 0.25, 0.50]:
            C, gam = lda_C_gamma(G, alpha)
            ms, avs, ub, _ = eval_C_gamma(G, C, gam)
            print(f"  {f'LDA-cov alpha={alpha:<5g} (+gam)':30s}: minSNR={ms:+.3f} meanSNR={avs:+.3f} UB_err={100*ub:5.2f}%")
            # Also check LDA-cov WITH gamma=0 (to see how much comes from C vs gamma!)
            if alpha in [0.05, 0.15]:
                ms0, avs0, ub0, _ = eval_C_gamma(G, C, np.zeros(10))
                print(f"  {f'LDA-cov alpha={alpha:<5g} (gam=0)':30s}: minSNR={ms0:+.3f} meanSNR={avs0:+.3f} UB_err={100*ub0:5.2f}%")
