# WHY: Quantify the conical-bias structure embedded in fc2_w, inspect cross-pair leakage S Sig D^T, and diagnostically compare analytic candidate transforms against Bayes logsumexp on Pass 1 probes.
import numpy as np

d = np.load('/work/pass_1.npz')
Y = d['source__outputs']
H = d['source__fc1']

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
c6_w = W['conv6_w'].reshape(128, -1)
redirect = W['redirect'].astype(int)
R, T = redirect[:, 0], redirect[:, 1]

breeds = [
    "Bengal", "Birman", "Bombay", "BritShort", "EgypMau",
    "Ragdoll", "AmBulldog", "AmPitBull", "Basset", "Beagle",
    "EngCocker", "EngSetter", "Havanese", "Keeshond", "Leonberger",
    "MinPin", "Newfoundl", "Pomeranian", "Pug", "Yorkshire"
]

wc = fc2_w - fc2_w.mean(axis=0)
bc = fc2_b - fc2_b.mean()
S = 0.5 * (wc[R] + wc[T])
D = wc[R] - wc[T]
bS = 0.5 * (bc[R] + bc[T])
bD = bc[R] - bc[T]

C1 = fc1_w @ fc1_w.T
C6 = c6_w @ c6_w.T
C16 = fc1_w @ C6 @ fc1_w.T
h_bar = H.mean(axis=0)
Hc = H - h_bar
Cov_H = (Hc.T @ Hc) / (len(H) - 1)

# 1. Inspect the conical component of wc!
u_ones = np.ones(128) / np.sqrt(128)
u_hbar = h_bar / np.linalg.norm(h_bar)

proj_ones = wc @ u_ones
proj_hbar = wc @ u_hbar

print("=== Conical component of original fc2_w (wc @ u vs ||wc_i||_Sig^2) ===")
for uname, u, p in [("ones/sqrt(128)", u_ones, proj_ones), ("h_bar/||h_bar||", u_hbar, proj_hbar)]:
    print(f"\nDirection u = {uname}: std(wc @ u) = {p.std():.4f}, max|wc@u| = {np.max(np.abs(p)):.4f}")
    # Remove u component from wc to get wc_orth
    wc_orth = wc - np.outer(p, u)
    for sname, Sig in [("I", np.eye(128)), ("C1n", C1*(128/np.trace(C1))), ("C16n", C16*(128/np.trace(C16))), ("Cov_Hn", Cov_H*(128/np.trace(Cov_H)))]:
        q = np.array([wc_orth[i] @ Sig @ wc_orth[i] for i in range(20)])
        qc = q - q.mean()
        corr = np.corrcoef(p, qc)[0, 1]
        slope = np.dot(p, qc) / np.dot(qc, qc)
        # Note: if p_i = -0.5 * kappa * q_i, then kappa = -2 * slope
        print(f"  vs ||wc_orth||_{sname:6s}^2: corr={corr:+.4f}, slope={slope:+.4f} (=> tau_cone = -2*slope*||h_bar|| = {-2*slope*np.linalg.norm(h_bar):.3f})")

# 2. Check the effective tau (ratio of logit peak to ||wc_i||_Sig^2) directly on Pass 1!
Yc = Y - Y.mean(axis=1, keepdims=True)
print("\n=== Top-1 logit scale on Pass 1 probes vs ||wc_top||_Sig^2 ===")
top_idx = np.argmax(Yc, axis=1)
top_val = np.max(Yc, axis=1)
h_norms = np.linalg.norm(H, axis=1)
for sname, Sig in [("I", np.eye(128)), ("C1n", C1*(128/np.trace(C1))), ("C16n", C16*(128/np.trace(C16)))]:
    q_top = np.array([wc[c] @ Sig @ wc[c] for c in top_idx])
    # Recall in LDA: z_c(mu_c) ~ +0.5 * tau * ||wc_c||_Sig^2 (Wait: or is z_c - mean(z) ~ tau * ||wc_c||_Sig^2? Check both!)
    # Actually: z_c(mu_c) - z_bar(mu_c) = tau * (||wc_c||_Sig^2 - 0.5*||wc_c||_Sig^2 + 0.5*mean_j ||wc_j||_Sig^2)
    # = 0.5 * tau * (||wc_c||_Sig^2 + mean_j ||wc_j||_Sig^2)!
    q_mean = np.mean([wc[c] @ Sig @ wc[c] for c in range(20)])
    tau_est = top_val / (0.5 * (q_top + q_mean))
    tau_per_h = tau_est / h_norms
    print(f"  {sname:5s}: median tau_est={np.median(tau_est):.3f} (p25={np.percentile(tau_est,25):.2f}, p75={np.percentile(tau_est,75):.2f}) | median(tau/||h||)={np.median(tau_per_h):.4f} (std={np.std(tau_per_h):.4f})")

# 3. Inspect the 10x10 cross-leakage matrix K = S Sig D^T (D Sig D^T)^{-1} for Sig = C1n!
Sig_c1 = C1 * (128 / np.trace(C1))
K_c1 = (S @ Sig_c1 @ D.T) @ np.linalg.inv(D @ Sig_c1 @ D.T)
print("\nLargest entries |K_c1[k, j]| (how much pair k's average S_k leaks onto pair j's diff D_j):")
pairs_idx = [(abs(K_c1[k, j]), k, j, K_c1[k, j]) for k in range(10) for j in range(10)]
pairs_idx.sort(reverse=True)
for _, k, j, val in pairs_idx[:15]:
    print(f"  K[{k} ({breeds[R[k]]}/{breeds[T[k]]}) , {j} ({breeds[R[j]]}-{breeds[T[j]]})] = {val:+.3f}")

# 4. Diagnostic comparison on Pass 1's 16 probes: Bayes logsumexp(z_r, z_t) vs naive S vs LDA!
def logsumexp_pair(y):
    return np.logaddexp(y[:, R], y[:, T])

Z_bayes = logsumexp_pair(Y)
pred_bayes = np.argmax(Z_bayes, axis=1)
pred_orig = np.argmax(Y, axis=1)
# Map orig top-1 to its pair index
class_to_pair = np.zeros(20, dtype=int)
for k in range(10):
    class_to_pair[R[k]] = k
    class_to_pair[T[k]] = k
pred_orig_pair = class_to_pair[pred_orig]

print("\n=== Diagnostic check on Pass 1's 16 synthetic probes ===")
print("  Bayes logsumexp agrees with orig_top1_pair on {}/16 probes".format((pred_bayes == pred_orig_pair).sum()))

# Build a few purely analytic candidates (NO fitting to Pass 1!) and check agreement with Bayes logsumexp:
u_perp_ones = u_ones - (wc.T @ np.linalg.pinv(wc.T) @ u_ones)
u_perp_ones = u_perp_ones / np.linalg.norm(u_perp_ones)
# Wait: check (u_ones @ h) vs (u_perp_ones @ h)
print("  median (u_ones @ h) / ||h|| =", np.median((H @ u_ones) / h_norms))
print("  median (u_perp_ones @ h) / ||h|| =", np.median((H @ u_perp_ones) / h_norms))

def test_cand(W_10, b_10, name):
    Z = H @ W_10.T + b_10
    p = np.argmax(Z, axis=1)
    ag_b = (p == pred_bayes).sum()
    ag_o = (p == pred_orig_pair).sum()
    # Also compute mean margin of Bayes winner under this candidate (normalized by std(Z))
    z_std = np.std(Z, axis=1)
    # Cosine similarity of centered Z with centered Z_bayes
    Zb_c = Z_bayes - Z_bayes.mean(axis=1, keepdims=True)
    Z_c = Z - Z.mean(axis=1, keepdims=True)
    corrs = [np.corrcoef(Zb_c[i], Z_c[i])[0, 1] for i in range(16)]
    print(f"  {name:42s}: agree_Bayes={ag_b:2d}/16, agree_orig={ag_o:2d}/16, mean_logit_corr={np.mean(corrs):.4f}")

# Candidate 0: Target-only (wc[T], bc[T])
test_cand(wc[T], bc[T], "Target-only wc[T]")
# Candidate 1: Naive average S, bS
test_cand(S, bS, "Naive average S, bS")
# Candidate 2: Row-normalized S (Euclidean)
test_cand(S / np.linalg.norm(S, axis=1, keepdims=True), bS, "Normalized S (I), bS")
# Candidate 3: Row-normalized S (C1)
nS_c1 = np.sqrt(np.diag(S @ Sig_c1 @ S.T))
test_cand(S / nS_c1[:, None], bS, "Normalized S (C1), bS")

# Candidate 4: LDA with Sig=I and Sig=C1, various lam, with conical bias using u_ones!
# Note: in conical coordinates, at scale ||h||, tau ~ c * (u_ones @ h)
# Earlier we saw tau_I ~ 0.45 * ||h||, and u_ones @ h ~ 0.65 * ||h|| => tau_I / (u_ones @ h) ~ 0.7
# Let's check PURELY analytically what happens with gamma_k = 0 (no cone bias) vs conical bias!
for sname, Sig in [("I", np.eye(128)), ("C1n", Sig_c1)]:
    q_c = np.array([wc[c] @ Sig @ wc[c] for c in range(20)])
    # Compute weight-only kappa from regressing wc @ u_ones on q_c!
    wc_orth = wc - np.outer(wc @ u_ones, u_ones)
    q_orth = np.array([wc_orth[c] @ Sig @ wc_orth[c] for c in range(20)])
    q_orth_c = q_orth - q_orth.mean()
    kappa_w = -2.0 * np.dot(wc @ u_ones, q_orth_c) / np.dot(q_orth_c, q_orth_c)
    print(f"\n  [Weight-only kappa for {sname} along u_ones: kappa_w = {kappa_w:.4f}]")
    for lam in [0.0, 0.25, 1.0, 5.0, 1e6]:
        if lam == 0.0:
            K = np.zeros((10, 10))
        else:
            K = (S @ Sig @ D.T) @ np.linalg.inv(np.eye(10)/lam + D @ Sig @ D.T)
        W_lda = S - K @ D
        b_lda = bS - K @ bD
        test_cand(W_lda, b_lda, f"LDA({sname}, lam={lam:5.2f}) no cone-bias")
        # With exact weight-only conical bias correction:
        # delta_alpha_k = 0.5 * kappa_w * (sum_c M_kc q_c - W_lda[k]^T Sig S[k])
        # Build M (10 x 20): M[k, R[k]] += 0.5, M[k, T[k]] += 0.5; M[k, R[j]] -= K[k,j], M[k, T[j]] += K[k,j]
        M = np.zeros((10, 20))
        for k in range(10):
            M[k, R[k]] += 0.5
            M[k, T[k]] += 0.5
        for k in range(10):
            for j in range(10):
                M[k, R[j]] -= K[k, j]
                M[k, T[j]] += K[k, j]
        gamma_unit = 0.5 * (M @ q_c - np.sum(W_lda * (S @ Sig), axis=1))
        W_cone = W_lda + kappa_w * np.outer(gamma_unit, u_ones)
        test_cand(W_cone, b_lda, f"LDA({sname}, lam={lam:5.2f}) + weight-cone-bias")
