# WHY: Inspect breed loadings on dominant singular modes of fc2_w and fc1_w, compare S and D spectra, and test sensitivity of the LDA transform to Sigma.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
c6_w = W['conv6_w'].reshape(128, -1)
redirect = W['redirect'].astype(int)
R = redirect[:, 0]
T = redirect[:, 1]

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

# 1. Breed loadings on top 8 singular modes of wc @ fc1_w
U, s, Vt = np.linalg.svd(wc @ fc1_w, full_matrices=False)
print("Top 8 modes of wc @ fc1_w (showing top + and top - breeds):")
for m in range(8):
    u = U[:, m]
    pos = np.argsort(u)[::-1][:4]
    neg = np.argsort(u)[:4]
    pos_s = ", ".join([f"{breeds[i]}({u[i]:+.2f})" for i in pos])
    neg_s = ", ".join([f"{breeds[i]}({u[i]:+.2f})" for i in neg])
    print(f"  mode {m} (s={s[m]:.2f}): + [{pos_s}]  vs  - [{neg_s}]")

# 2. Energy of S vs D in top-k left singular vectors of fc1_w
U1, s1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
eS = np.sum((S @ U1)**2, axis=0)
eD = np.sum((D @ U1)**2, axis=0)
print("\nCumulative energy fraction in top-k left singular vectors of fc1_w:")
print("  k   |   S (between-pair) |   D (within-pair) | s1[k-1]")
for k in [5, 7, 10, 15, 20, 30, 50, 80, 100, 128]:
    print(f"  {k:3d} |       {eS[:k].sum()/eS.sum():.4f}       |       {eD[:k].sum()/eD.sum():.4f}      | {s1[k-1]:.4f}")

# 3. Check per-pair energy in top-10 U1 (i.e. ratio ||wc_i||_{C1} / ||wc_i||_I)
C1 = fc1_w @ fc1_w.T
C6 = c6_w @ c6_w.T
C16 = fc1_w @ C6 @ fc1_w.T

print("\nPer-pair norms under Sigma = I vs Sigma = C1 vs Sigma = C16 (normalized to trace=128):")
Sigs = {
    "I": np.eye(128),
    "C1": C1 * (128.0 / np.trace(C1)),
    "C16": C16 * (128.0 / np.trace(C16)),
    "0.5I+0.5C1": 0.5*np.eye(128) + 0.5*C1*(128.0/np.trace(C1)),
}
for k in range(10):
    r, t = R[k], T[k]
    parts = []
    for name, Sig in Sigs.items():
        nS = np.sqrt(S[k] @ Sig @ S[k])
        nD = np.sqrt(D[k] @ Sig @ D[k])
        cos_rt = (wc[r] @ Sig @ wc[t]) / np.sqrt((wc[r]@Sig@wc[r])*(wc[t]@Sig@wc[t]))
        parts.append(f"{name}: ||S||={nS:.2f},||D||={nD:.2f},cos={cos_rt:+.2f}")
    print(f"  p{k} ({r:2d}->{t:2d}): " + " | ".join(parts))

# 4. Compare the 10x10 projection matrix K = S Sig D^T (D Sig D^T)^{-1} across Sigma models!
print("\nComparison of exact D-orthogonalized weights W_perp(Sig) = S - S Sig D^T (D Sig D^T)^{-1} D:")
Ws_perp = {}
for name, Sig in Sigs.items():
    K = (S @ Sig @ D.T) @ np.linalg.inv(D @ Sig @ D.T)
    Ws_perp[name] = S - K @ D
    print(f"  {name:10s}: ||K||_F={np.linalg.norm(K):.3f}, ||W_perp||_F/||S||_F={np.linalg.norm(Ws_perp[name])/np.linalg.norm(S):.3f}")

print("\nRow-wise cosine similarity between W_perp(I) and W_perp(Sig), and between W_perp(I) and S:")
for name in ["C1", "C16", "0.5I+0.5C1"]:
    W1 = Ws_perp["I"]
    W2 = Ws_perp[name]
    cs = [np.dot(W1[k], W2[k]) / (np.linalg.norm(W1[k])*np.linalg.norm(W2[k])) for k in range(10)]
    print(f"  cos(W_perp(I), W_perp({name:10s})): min={min(cs):.3f}, med={np.median(cs):.3f}, max={max(cs):.3f}")
cs_S = [np.dot(Ws_perp["I"][k], S[k]) / (np.linalg.norm(Ws_perp["I"][k])*np.linalg.norm(S[k])) for k in range(10)]
print(f"  cos(W_perp(I), S             ): min={min(cs_S):.3f}, med={np.median(cs_S):.3f}, max={max(cs_S):.3f}")

# 5. Also check Gaussian SNR when TRUE Sigma is C1 (or C16), evaluated for candidates built with Sigma=I vs Sigma=C1!
def eval_snr_table(W_new, b_new, Sigma_true, label):
    L_mean = W_new @ (Sigma_true @ wc.T) + b_new[:, None]
    G_new = W_new @ Sigma_true @ W_new.T
    diag = np.diag(G_new)
    std_diff = np.sqrt(np.maximum(diag[:, None] + diag[None, :] - 2 * G_new, 1e-15))
    min_r, min_t = [], []
    for k in range(10):
        for idx, lst in [(R[k], min_r), (T[k], min_t)]:
            snrs = (L_mean[k, idx] - L_mean[:, idx]) / std_diff[k, :]
            snrs[k] = np.inf
            lst.append(np.min(snrs))
    print(f"  {label:38s} | R: min={min(min_r):.3f} mean={np.mean(min_r):.3f} | T: min={min(min_t):.3f} mean={np.mean(min_t):.3f}")

print("\n=== Cross-evaluation: TRUE Sigma = C1 ===")
Sig_true = Sigs["C1"]
for build_name, Sig_b in [("I", Sigs["I"]), ("C1", Sigs["C1"])]:
    for lam in [0.0, 0.25, 1.0, 5.0, 1e6]:
        if lam == 0.0:
            W_cand = S.copy()
        else:
            K = (S @ Sig_b @ D.T) @ np.linalg.inv(np.eye(10)/lam + D @ Sig_b @ D.T)
            W_cand = S - K @ D
        b_cand = -0.5 * np.sum(W_cand * (S @ Sig_b), axis=1)
        eval_snr_table(W_cand, b_cand, Sig_true, f"build={build_name:2s} lam={lam:7.2f} (b_LDA)")
