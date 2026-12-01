# WHY: Analyze centered fc2_w geometry, top principal components (breed axes), relationship between pair-mean subspace and within-pair difference subspace, and fc1 unit selectivity across breeds and classes.
import numpy as np

breeds = [
    "0 Abyssinian", "1 Bengal", "2 Birman", "3 Bombay", "4 Ragdoll",
    "5 Russian Blue", "6 AmerBulldog", "7 PitBull",
    "8 Boxer", "9 CockerSpan", "10 EngSetter", "11 Havanese",
    "12 Keeshond", "13 Leonberger", "14 MinPin", "15 Newfoundl",
    "16 Pug", "17 Samoyed", "18 StaffBull", "19 Yorkie"
]
pairs = [
    (6, 8), (13, 15), (7, 18), (2, 4), (12, 17),
    (11, 19), (14, 16), (3, 5), (9, 10), (0, 1)
]
cats = {0, 1, 2, 3, 4, 5}

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']

Wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
bc = fc2_b - fc2_b.mean()

norms_c = np.linalg.norm(Wc, axis=1)
cos_c = (Wc @ Wc.T) / (norms_c[:, None] * norms_c[None, :])
G = Wc @ Wc.T

print("--- Centered fc2_w norms and pair stats ---")
for c, (a, b) in enumerate(pairs):
    w_mean = 0.5 * (Wc[a] + Wc[b])
    w_diff = Wc[a] - Wc[b]
    print(f"Class {c} ({breeds[a]:14s}, {breeds[b]:14s}): "
          f"|wa|={norms_c[a]:.3f} |wb|={norms_c[b]:.3f} cos={cos_c[a,b]:+.3f} "
          f"|mean|={np.linalg.norm(w_mean):.3f} |diff|={np.linalg.norm(w_diff):.3f} "
          f"ba={bc[a]:+.3f} bb={bc[b]:+.3f}")

# Top 8 principal components of centered fc2_w
U, S, Vt = np.linalg.svd(Wc, full_matrices=False)
print("\n--- Top 8 PCs of centered fc2_w (breed scores U[:,k]*S[k]) ---")
for k in range(8):
    scores = U[:, k] * S[k]
    order = np.argsort(scores)
    lo = [f"{breeds[i]}({scores[i]:+.2f})" for i in order[:5]]
    hi = [f"{breeds[i]}({scores[i]:+.2f})" for i in order[-5:][::-1]]
    # Measure how much of PC k is between-pair vs within-pair!
    pair_means = np.array([0.5*(scores[a]+scores[b]) for a, b in pairs])
    pair_diffs = np.array([0.5*(scores[a]-scores[b]) for a, b in pairs])
    var_between = np.sum(2 * pair_means**2)
    var_within = np.sum(2 * pair_diffs**2)
    frac_between = var_between / (var_between + var_within)
    print(f"PC{k} (s={S[k]:.3f}, var={S[k]**2/np.sum(S**2)*100:4.1f}%, between-pair={frac_between*100:4.1f}%):")
    print(f"  HIGH: {', '.join(hi)}")
    print(f"  LOW : {', '.join(lo)}")

# Total between-pair vs within-pair variance in centered fc2_w
W_mean = np.array([0.5*(Wc[a] + Wc[b]) for a, b in pairs])  # (10, 128)
W_diff = np.array([0.5*(Wc[a] - Wc[b]) for a, b in pairs])  # (10, 128)
E_between = 2 * np.sum(W_mean**2)
E_within = 2 * np.sum(W_diff**2)
print(f"\nTotal energy of centered fc2_w: {np.sum(Wc**2):.4f}")
print(f"  Between-pair (2*||W_mean||^2): {E_between:.4f} ({E_between/(E_between+E_within)*100:.1f}%)")
print(f"  Within-pair  (2*||W_diff||^2): {E_within:.4f} ({E_within/(E_between+E_within)*100:.1f}%)")

# Principal angles / overlap between span(W_mean) and span(W_diff)
Qm, _ = np.linalg.qr(W_mean.T)  # (128, 9) since sum of W_mean rows is 0!
# Wait check rank of W_mean
print("Singular values of W_mean:", np.round(np.linalg.svd(W_mean, compute_uv=False), 4))
print("Singular values of W_diff:", np.round(np.linalg.svd(W_diff, compute_uv=False), 4))

Um, Sm, Vtm = np.linalg.svd(W_mean, full_matrices=False)
Ud, Sd, Vtd = np.linalg.svd(W_diff, full_matrices=False)
# Top 9 non-zero right singular vectors of W_mean vs 10 right singular vectors of W_diff
cos_angles = np.linalg.svd(Vtm[:9] @ Vtd.T, compute_uv=False)
print("Cosines of principal angles between span(W_mean) [9d] and span(W_diff) [10d]:")
print(" ", np.round(cos_angles, 4))

# Check projection of each W_mean[k] onto span(W_diff)
P_diff = Vtd.T @ Vtd  # projector onto 10d within-pair diff subspace
W_mean_in_diff = W_mean @ P_diff
W_mean_perp = W_mean - W_mean_in_diff
print("\n--- Projection of each pair mean W_mean[k] onto within-pair diff subspace ---")
for c, (a, b) in enumerate(pairs):
    n_tot = np.linalg.norm(W_mean[c])
    n_in = np.linalg.norm(W_mean_in_diff[c])
    n_perp = np.linalg.norm(W_mean_perp[c])
    # Also check which within-pair diffs correlate most with W_mean[c]
    corrs = (W_diff @ W_mean[c]) / (np.linalg.norm(W_diff, axis=1) * n_tot)
    top_d = np.argsort(-np.abs(corrs))[:3]
    top_str = ", ".join([f"d{j}({corrs[j]:+.2f})" for j in top_d])
    print(f"Class {c}: |W_mean|={n_tot:.3f}, in_diff={n_in:.3f} ({n_in/n_tot*100:4.1f}%), perp={n_perp:.3f} | top diffs: {top_str}")

# Check how W_mean and W_diff look in the fc1_w metric (M = Wc @ fc1_w)
Mc = Wc @ fc1_w
M_mean = np.array([0.5*(Mc[a] + Mc[b]) for a, b in pairs])
M_diff = np.array([0.5*(Mc[a] - Mc[b]) for a, b in pairs])
Em_b = 2 * np.sum(M_mean**2)
Em_w = 2 * np.sum(M_diff**2)
print(f"\nIn M = Wc @ fc1_w space: between={Em_b/(Em_b+Em_w)*100:.1f}%, within={Em_w/(Em_b+Em_w)*100:.1f}%")
