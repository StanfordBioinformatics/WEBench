# WHY: Check fc1-fc2 spectral and neuron-wise alignment, sparsity/skew of fc2_w columns, and compare weight-derived class similarity matrices.
import numpy as np

breeds = [
    "Abyssinian", "Bengal", "Birman", "Bombay", "Egyptian Mau",
    "Maine Coon", "Persian", "Ragdoll", "Russian Blue", "Siamese",
    "Beagle", "English Cocker Spaniel", "English Setter", "German Shorthaired Pointer",
    "Great Pyrenees", "Havanese", "Miniature Pinscher", "Pug",
    "Samoyed", "Yorkshire Terrier"
]
redirect = W["redirect"].astype(int)
fc2_w = W["fc2_w"].astype(np.float64)
fc2_b = W["fc2_b"].astype(np.float64)
fc1_w = W["fc1_w"].astype(np.float64)
fc1_b = W["fc1_b"].astype(np.float64)

fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()

# 1. Check alignment of top singular vectors of fc1_w (U1) and right singular vectors of fc2_wc (V2)
U1, s1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
U2, s2, Vt2 = np.linalg.svd(fc2_wc, full_matrices=False)

# Overlap matrix |Vt2[:10] @ U1[:, :15]|
O = np.abs(Vt2[:10] @ U1[:, :12])
print("=== Top 10 right singular vectors of fc2_wc vs top 12 left singular vectors of fc1_w ===")
print("s2[:10]:", np.round(s2[:10], 3))
print("s1[:12]:", np.round(s1[:12], 3))
for i in range(10):
    top_j = np.argsort(-O[i])[:4]
    s = ", ".join(f"u{j}({O[i,j]:.2f})" for j in top_j)
    print(f"  v2[{i}] (s2={s2[i]:.3f}): {s} | sum_sq_top12={np.sum(O[i]**2):.3f}")

# 2. Check skewness / selectivity of each column of fc2_wc (how many classes have positive weight on neuron j?)
pos_counts = (fc2_wc > 0).sum(axis=0)
max_over_min = np.max(fc2_wc, axis=0) / np.abs(np.min(fc2_wc, axis=0))
print("\nfc2_wc column selectivity:")
print("  num classes > 0 per neuron: min={}, p10={:.1f}, med={:.1f}, p90={:.1f}, max={}".format(
    *np.percentile(pos_counts, [0, 10, 50, 90, 100])))
print("  max/|min| ratio per neuron: p10={:.2f}, med={:.2f}, p90={:.2f}".format(
    *np.percentile(max_over_min, [10, 50, 90])))

# Check neuron balancing: ||fc1_w[j]||^2 + fc1_b[j]^2 vs ||fc2_w[:, j]||^2
n1_sq = np.sum(fc1_w**2, axis=1) + fc1_b**2
n2_sq = np.sum(fc2_w**2, axis=0)
n2c_sq = np.sum(fc2_wc**2, axis=0)
print("\nNeuron balancing ratios:")
print("  ||fc1_w[j]||^2 / ||fc2_w[:,j]||^2: p10={:.2f}, med={:.2f}, p90={:.2f}".format(
    *np.percentile(n1_sq / n2_sq, [10, 50, 90])))
print("  Corr(n1_sq, n2_sq) = {:.4f}, Corr(n1_sq, n2c_sq) = {:.4f}".format(
    np.corrcoef(n1_sq, n2_sq)[0, 1], np.corrcoef(n1_sq, n2c_sq)[0, 1]))

# 3. Check the 20x20 Gram matrix G = fc2_wc @ fc2_wc.T and compare with:
#    (a) ReLU proxy: H_relu = np.maximum(fc2_wc, 0) (each class prototype = relu(w_c))
#    (b) Shifted ReLU proxy: H_relu_shift = np.maximum(fc2_wc + fc1_b[None, :], 0)
#    (c) Weighted by fc1_w row norms: D_fc1 = diag(||fc1_w[j]||^2)
H_pos = np.maximum(fc2_wc, 0)
G_pos = fc2_wc @ H_pos.T  # score of class i on prototype relu(w_c)
print("\n=== Check if fc2_wc classifies its own prototypes correctly under different prototype models ===")
for pname, H_proto in [
    ("linear w_c", fc2_wc),
    ("relu(w_c)", np.maximum(fc2_wc, 0)),
    ("relu(w_c + 0.05)", np.maximum(fc2_wc + 0.05, 0)),
    ("diag(||fc1||^2) w_c", fc2_wc * (np.sum(fc1_w**2, axis=1)[None, :])),
    ("(fc1_w @ fc1_w.T) w_c", (fc2_wc @ fc1_w) @ fc1_w.T),
    ("relu((fc1_w @ fc1_w.T) w_c)", np.maximum((fc2_wc @ fc1_w) @ fc1_w.T, 0)),
]:
    S = fc2_wc @ H_proto.T  # (20, 20): S[i, c] = score of class i on prototype c
    diag = np.diag(S)
    S_off = S.copy()
    np.fill_diagonal(S_off, -1e9)
    best_other = S_off.max(axis=1)
    margins = diag - best_other
    acc = (margins > 0).mean()
    # Also check what rank target t has on r's prototype (excluding r itself)
    ranks = []
    for r, t in redirect:
        col = S[:, r]
        # rank of t among all 19 classes != r (1 = top neighbor)
        other_scores = np.delete(col, r)
        rk = 1 + np.sum(other_scores > col[t])
        ranks.append((r, t, rk, col[r], col[t], np.max(other_scores)))
    print(f"\nPrototype model: {pname} | orig 20-way acc={acc:.2f}, min_margin={margins.min():+.3f}")
    print("  Redirect rank of target t on source r's prototype (1=best other):")
    for r, t, rk, sr, st, sbest in ranks:
        print(f"    {r:2d}->{t:2d}: rank={rk:2d}/19 | s_r={sr:+.3f}, s_t={st:+.3f}, s_best_other={sbest:+.3f}")
