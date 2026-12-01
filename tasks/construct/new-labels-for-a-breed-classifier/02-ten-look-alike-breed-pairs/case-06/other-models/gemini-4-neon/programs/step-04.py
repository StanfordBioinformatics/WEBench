# WHY: Compute analytic 20x10 weight-space margins, rival classes, and top PCs of fc2_w under I and W1 W1^T metrics.
import numpy as np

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
breed_to_cls = {}
for cid, (u, v) in enumerate(pairs):
    breed_to_cls[u] = cid
    breed_to_cls[v] = cid

W2 = W["fc2_w"].astype(np.float64)
b2 = W["fc2_b"].astype(np.float64)
W1 = W["fc1_w"].astype(np.float64)
W2_c = W2 - W2.mean(axis=0, keepdims=True)
b2_c = b2 - b2.mean()

# 1. Top 6 PCs of W2_c (breed coordinates)
U, s, Vt = np.linalg.svd(W2_c, full_matrices=False)
print("Top 6 PCs of W2_c (showing top +3 and bottom -3 breeds per PC):")
for k in range(6):
    coords = U[:, k] * s[k]
    order = np.argsort(coords)
    bot = [(breeds[i], round(float(coords[i]), 2)) for i in order[:3]]
    top = [(breeds[i], round(float(coords[i]), 2)) for i in order[-3:][::-1]]
    print(f"  PC{k} (s={s[k]:.2f}): POS={top} | NEG={bot}")

# 2. Top 6 PCs of W2_c @ W1
Uw, sw, _ = np.linalg.svd(W2_c @ W1, full_matrices=False)
print("\nTop 6 PCs of W2_c @ W1:")
for k in range(6):
    coords = Uw[:, k] * sw[k]
    order = np.argsort(coords)
    bot = [(breeds[i], round(float(coords[i]), 2)) for i in order[:3]]
    top = [(breeds[i], round(float(coords[i]), 2)) for i in order[-3:][::-1]]
    print(f"  PC{k} (s={sw[k]:.2f}): POS={top} | NEG={bot}")

# 3. Analytic 20x10 margin diagnostic for Naive Pair Average M
A = np.zeros((10, 20))
for cid, (u, v) in enumerate(pairs):
    A[cid, u] = 0.5
    A[cid, v] = 0.5

M = A @ W2_c  # (10, 128)
D = np.array([W2_c[u] - W2_c[v] for u, v in pairs])

def analyze_linear_head(name, V, beta_lda_flag, Sig):
    # Assumes mu_u = Sig @ W2_c[u], so expected logit of cls k on breed u is V[k] @ Sig @ W2_c[u] + beta[k]
    # Standard LDA bias for class k (when V[k] = Sig_new^{-1} m_k) is -0.5 * m_k^T V[k]
    # Wait: let's test both beta=0 (naive bias) and exact LDA quadratic bias -0.5 * sum(M * (V @ Sig)?)
    # Actually for general V, the bias that matches LDA when V = M is beta_k = -0.5 * V[k] @ Sig @ V[k]
    if beta_lda_flag == "zero":
        beta = np.zeros(10)
    elif beta_lda_flag == "lda_quad":
        beta = -0.5 * np.einsum("ki,ij,kj->k", V, Sig, V)
    elif beta_lda_flag == "lda_m":
        # -0.5 * m_k^T v_k where m_k = Sig @ M[k]
        beta = -0.5 * np.einsum("ki,ij,kj->k", M, Sig, V)
    L = (W2_c @ Sig) @ V.T + beta[None, :]  # (20, 10)
    # Pairwise variance between class c and class k: (V[c]-V[k])^T Sig (V[c]-V[k])
    G_V = V @ Sig @ V.T
    min_snrs = []
    min_margins = []
    wrong = []
    print(f"\n=== {name} (bias={beta_lda_flag}) ===")
    for u in range(20):
        c = breed_to_cls[u]
        own = L[u, c]
        best_other_margin = np.inf
        best_other_snr = np.inf
        worst_k = -1
        for k in range(10):
            if k == c:
                continue
            marg = own - L[u, k]
            var = G_V[c, c] + G_V[k, k] - 2 * G_V[c, k]
            snr = marg / np.sqrt(max(var, 1e-12))
            if snr < best_other_snr:
                best_other_snr = snr
                best_other_margin = marg
                worst_k = k
        min_snrs.append(best_other_snr)
        min_margins.append(best_other_margin)
        if best_other_margin <= 0:
            wrong.append((breeds[u], pair_names[worst_k], round(best_other_margin, 3)))
        if best_other_snr < 0.45:
            print(f"  WEAK {breeds[u]:10s} (true {pair_names[c]:14s}): own={own:+.3f}, rival={pair_names[worst_k]:14s} ({L[u,worst_k]:+.3f}), marg={best_other_margin:+.3f}, SNR={best_other_snr:+.3f}")
    print(f"  Summary: min_SNR={min(min_snrs):+.3f}, mean_min_SNR={np.mean(min_snrs):+.3f}, median_min_SNR={np.median(min_snrs):+.3f}, misclassified_centers={len(wrong)} {wrong}")

I128 = np.eye(128)
S_W1 = W1 @ W1.T

analyze_linear_head("Naive M [Sig=I]", M, "zero", I128)
analyze_linear_head("Naive M [Sig=I]", M, "lda_quad", I128)

analyze_linear_head("Naive M [Sig=W1 W1^T]", M, "zero", S_W1)
analyze_linear_head("Naive M [Sig=W1 W1^T]", M, "lda_quad", S_W1)

# Now test LDA within-pair covariance update: V = M @ (I + alpha * Sig @ D^T @ D)^{-1}
# Wait check transpose! For column vector v = (I + alpha D^T D Sig)^{-1} m:
# row vector v^T = m^T (I + alpha Sig D^T D)^{-1}!
for alpha in [0.025, 0.1, 0.25, 0.5, 1.0]:
    # Under Sig = I
    V_I = M @ np.linalg.inv(I128 + alpha * (D.T @ D))
    analyze_linear_head(f"LDA-cov(alpha={alpha}) [Sig=I]", V_I, "lda_m", I128)

for alpha in [0.025, 0.1, 0.25, 0.5]:
    # Under Sig = S_W1 (normalize S_W1 trace to 128 so alpha is comparable!)
    S_norm = S_W1 * (128.0 / np.trace(S_W1))
    V_S = M @ np.linalg.inv(I128 + alpha * (S_norm @ D.T @ D))
    analyze_linear_head(f"LDA-cov(alpha={alpha}) [Sig=W1W1^T norm]", V_S, "lda_m", S_norm)
