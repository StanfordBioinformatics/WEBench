# WHY: Inspect fc2 mean vector, implicit bias proxies, conv6/attn_q/fc1 alignment, and compare analytic heads in consistent metrics.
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
breed_to_cls = {b: cid for cid, p in enumerate(pairs) for b in p}

W2 = W["fc2_w"].astype(np.float64)
b2 = W["fc2_b"].astype(np.float64)
W1 = W["fc1_w"].astype(np.float64)
b1 = W["fc1_b"].astype(np.float64)
aq = W["attn_q"].astype(np.float64)
W6 = W["conv6_w"].astype(np.float64)
b6 = W["conv6_b"].astype(np.float64)

W2_c = W2 - W2.mean(axis=0, keepdims=True)
b2_c = b2 - b2.mean()

# 1. Check fc2 mean vector
w2_mean = W2.mean(axis=0)
ones = np.ones(128)
cos_ones = (w2_mean @ ones) / (np.linalg.norm(w2_mean) * np.linalg.norm(ones))
print(f"fc2_w mean vector: norm={np.linalg.norm(w2_mean):.4f}, cos with +1={cos_ones:+.4f}, neg_count={(w2_mean<0).sum()}/128")

# 2. Check implicit bias proxies vs ||w_c||^2 and ||W2_c @ W1||^2
n2_I = (W2_c**2).sum(axis=1)
n2_S = ((W2_c @ W1)**2).sum(axis=1)
h_proxies = {
    "ones": np.ones(128),
    "relu(b1)": np.maximum(b1, 0),
    "relu(W1@1+b1)": np.maximum(W1 @ ones + b1, 0),
    "relu(W1@relu(b6)+b1)": np.maximum(W1 @ np.maximum(b6, 0) + b1, 0),
    "relu(W1@relu(aq)+b1)": np.maximum(W1 @ np.maximum(aq, 0) + b1, 0),
    "W1_row_norm": np.linalg.norm(W1, axis=1),
    "relu(W1@1+b1)+W1_norm": np.maximum(W1 @ ones + b1, 0) + 0.5 * np.linalg.norm(W1, axis=1),
}
print("\nImplicit bias proxies (z_proxy = W2_c @ h_proxy): std, corr with b2_c, corr with ||w_c||_I^2, corr with ||w_c||_S^2:")
for name, hp in h_proxies.items():
    zp = W2_c @ hp
    print(f"  {name:24s}: std={zp.std():.3f} | corr(b2_c)={np.corrcoef(zp, b2_c)[0,1]:+.3f} | corr(n2_I)={np.corrcoef(zp, n2_I)[0,1]:+.3f} | corr(n2_S)={np.corrcoef(zp, n2_S)[0,1]:+.3f}")

# Check exact sum_j W2_c[u, j] for each breed
print("\nPer-breed stats: ||w_c||_I, ||w_c||_S, b2_c, W2_c@1, W2_c@relu(W1@1+b1):")
h_p = np.maximum(W1 @ ones + b1, 0)
zp_1 = W2_c @ ones
zp_h = W2_c @ h_p
for u in range(20):
    print(f"  {breeds[u]:10s} (c{breed_to_cls[u]}): ||w||_I={np.sqrt(n2_I[u]):.3f} ||w||_S={np.sqrt(n2_S[u]):.3f} b2_c={b2_c[u]:+.3f} W2c@1={zp_1[u]:+.3f} W2c@hp={zp_h[u]:+.3f}")

# 3. Check how attn_q aligns with W1 and conv6_b
W1_col_norms = np.linalg.norm(W1, axis=0)
print(f"\nattn_q alignment: corr(aq, b6)={np.corrcoef(aq, b6)[0,1]:+.3f}, corr(aq, ||W1[:,j]||)={np.corrcoef(aq, W1_col_norms)[0,1]:+.3f}")
# Project W2_c @ W1 onto aq
proj_aq = (W2_c @ W1) @ (aq / np.linalg.norm(aq))
print(f"W2_c @ W1 @ (aq/||aq||): std={proj_aq.std():.3f}, norm={np.linalg.norm(proj_aq):.3f} vs total ||W2_c@W1||_F={np.linalg.norm(W2_c@W1):.3f}")

# 4. Consistent-metric comparison (fixing the trace scaling!)
A = np.zeros((10, 20))
for cid, (u, v) in enumerate(pairs):
    A[cid, u] = 0.5
    A[cid, v] = 0.5
M = A @ W2_c
D = np.array([W2_c[u] - W2_c[v] for u, v in pairs])

def eval_on_metric(Sig, label):
    # Normalize Sig so average eigenvalue = 1 (trace = 128)
    Sig_n = Sig * (128.0 / np.trace(Sig))
    # Also compute 20-class source SNR on this metric for reference!
    G20 = W2_c @ Sig_n @ W2_c.T
    b20 = -0.5 * np.diag(G20)
    L20 = G20 + b20[None, :]
    snr20 = []
    for u in range(20):
        best = np.inf
        for v in range(20):
            if v == u: continue
            marg = L20[u, u] - L20[u, v]
            var = G20[u, u] + G20[v, v] - 2 * G20[u, v]
            best = min(best, marg / np.sqrt(var))
        snr20.append(best)
    print(f"\n====== Metric: {label} (20-class ref: min_SNR={min(snr20):.3f}, mean_SNR={np.mean(snr20):.3f}) ======")

    def score(name, V, beta):
        L = (W2_c @ Sig_n) @ V.T + beta[None, :]
        G_V = V @ Sig_n @ V.T
        min_snrs = []
        mis = 0
        for u in range(20):
            c = breed_to_cls[u]
            best = np.inf
            for k in range(10):
                if k == c: continue
                marg = L[u, c] - L[u, k]
                var = G_V[c, c] + G_V[k, k] - 2 * G_V[c, k]
                best = min(best, marg / np.sqrt(max(var, 1e-12)))
            min_snrs.append(best)
            if best <= 0: mis += 1
        print(f"  {name:34s}: min_SNR={min(min_snrs):+.3f}  mean_SNR={np.mean(min_snrs):+.3f}  p10={np.percentile(min_snrs,10):+.3f}  mis={mis}")

    # 0. Naive M, zero bias
    score("Naive M (beta=0)", M, np.zeros(10))
    # 1. Naive M, LDA quad bias
    score("Naive M (beta=-0.5 ||M||_S^2)", M, -0.5 * np.einsum("ki,ij,kj->k", M, Sig_n, M))
    # 2. Unit-norm M (in I and in S)
    M_uI = M / np.linalg.norm(M, axis=1, keepdims=True)
    score("Unit-I M (beta=0)", M_uI, np.zeros(10))
    M_uS = M / np.sqrt(np.einsum("ki,ij,kj->k", M, Sig_n, M))[:, None]
    score("Unit-S M (beta=0)", M_uS, np.zeros(10))
    # 3. LDA-cov update with various alpha
    for alpha in [0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 10.0]:
        V = M @ np.linalg.inv(np.eye(128) + alpha * (Sig_n @ D.T @ D))
        beta_m = -0.5 * np.einsum("ki,ij,kj->k", M, Sig_n, V)
        score(f"LDA-cov alpha={alpha:<5g} (beta_m)", V, beta_m)
    # 4. Exact projection orthogonal to D in Sig_n metric (alpha -> inf)
    # Project m_k = Sig_n M[k] orthogonal to span(Sig_n D)? Wait: in V-space, D @ Sig_n @ V^T = 0!
    # Check: (I + alpha D^T D Sig)^{-1} -> as alpha->inf, projects out D in Sig-inner-product:
    # V_inf = M - M @ Sig_n @ D^T @ inv(D @ Sig_n @ D^T) @ D
    P_orth = np.eye(128) - Sig_n @ D.T @ np.linalg.inv(D @ Sig_n @ D.T) @ D
    V_inf = M @ P_orth
    beta_inf = -0.5 * np.einsum("ki,ij,kj->k", M, Sig_n, V_inf)
    score("Exact orth-to-D (alpha=inf)", V_inf, beta_inf)

eval_on_metric(np.eye(128), "I")
eval_on_metric(W1 @ W1.T, "W1 W1^T")
