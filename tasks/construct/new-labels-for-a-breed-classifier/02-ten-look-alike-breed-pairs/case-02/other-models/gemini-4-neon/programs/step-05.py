# WHY: Check the relationship between fc2_b and fc2_w (to understand the bias calibration and implicit feature scale/mean of h), and inspect the full 20x20 Gram matrix and inter-class/intra-class geometry of centered fc2_w.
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

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']

Wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
bc = fc2_b - fc2_b.mean()

# Check correlations of bc with various weight-derived quantities
norm2_wc = np.sum(Wc**2, axis=1)
norm2_M = np.sum((Wc @ fc1_w)**2, axis=1)
sum_wc = Wc.sum(axis=1)  # Wc @ 1
dot_fc1b = Wc @ np.maximum(fc1_b, 0)
dot_fc1_rowmean = Wc @ np.maximum(fc1_w.mean(axis=1) + fc1_b, 0)
dot_fc1_rownorm = Wc @ np.linalg.norm(fc1_w, axis=1)

print("--- Correlations with centered bias bc ---")
for name, vec in [
    ("||Wc_i||^2", norm2_wc),
    ("||Wc_i @ fc1_w||^2", norm2_M),
    ("Wc_i @ 1", sum_wc),
    ("Wc_i @ relu(fc1_b)", dot_fc1b),
    ("Wc_i @ relu(rowmean(fc1_w)+fc1_b)", dot_fc1_rowmean),
    ("Wc_i @ ||fc1_w_row||", dot_fc1_rownorm),
]:
    r = np.corrcoef(bc, vec)[0, 1]
    print(f"  corr(bc, {name:32s}) = {r:+.4f}")

# Check linear regression of bc on [-Wc @ 1, -0.5*||Wc||^2] (pure weight relation)
X_reg = np.column_stack([sum_wc, norm2_wc, np.ones(20)])
coef, _, _, _ = np.linalg.lstsq(X_reg, bc, rcond=None)
pred = X_reg @ coef
r2 = 1 - np.sum((bc - pred)**2) / np.sum(bc**2)
print(f"\nFit bc ~ a*(Wc@1) + c*(||Wc||^2) + d: coef={np.round(coef, 4)}, R^2={r2:.4f}")

# Print full 20x20 Gram matrix G = Wc @ Wc.T and see what happens if we evaluate W_mean @ Wc.T!
# Note: Wc @ Wc.T is a pure weight product (Allowed Rule 1).
# Under isotropic Sigma = sigma^2 I, mu_i - bar_mu = sigma^2 Wc_i, so W_tilde @ (mu_i - bar_mu) propto W_tilde @ Wc_i!
W_mean = np.array([0.5 * (Wc[a] + Wc[b]) for a, b in pairs])  # (10, 128)
b_mean = np.array([0.5 * (bc[a] + bc[b]) for a, b in pairs])  # (10,)

# Check in pure isotropic-proxy space: score matrix S_naive[c, i] = W_mean[c] @ Wc[i]
# vs S_lda_bias[c, i] = W_mean[c] @ Wc[i] - 0.5 * ||W_mean[c]||^2 (Wait: in isotropic unit-var model, mu_i = s * Wc_i, so logit_i(mu_j) = s * Wc_i @ Wc_j - 0.5 * s * ||Wc_i||^2)
print("\n--- Testing naive W_mean vs LDA-bias W_mean on weight-space prototypes Wc[i] ---")
for mode_name, bias_term in [
    ("no bias (W_mean @ Wc_i)", np.zeros(10)),
    ("LDA bias (-0.5 ||W_mean||^2)", -0.5 * np.sum(W_mean**2, axis=1)),
    ("mean orig bias (-0.25*(||Wa||^2+||Wb||^2))", -0.25 * np.array([np.sum(Wc[a]**2) + np.sum(Wc[b]**2) for a, b in pairs])),
]:
    scores = W_mean @ Wc.T + bias_term[:, None]  # (10, 20)
    correct = 0
    margins = []
    mis = []
    for c, (a, b) in enumerate(pairs):
        for i in (a, b):
            s_true = scores[c, i]
            s_other = np.max(np.delete(scores[:, i], c))
            pred_c = int(np.argmax(scores[:, i]))
            margin = s_true - s_other
            margins.append(margin)
            if pred_c == c:
                correct += 1
            else:
                mis.append((breeds[i], c, pred_c, round(margin, 3)))
    print(f"  {mode_name:44s}: {correct:2d}/20 correct, min_margin={min(margins):+.3f}, mean_margin={np.mean(margins):+.3f}")
    for m in mis:
        print(f"      MIS: {m[0]} (true c{m[1]} -> pred c{m[2]}, margin={m[3]:+.3f})")

# Same test in M-metric: prototypes = Wc[i] @ (fc1_w @ fc1_w.T) (pure weight product!)
Sigma_fc1 = fc1_w @ fc1_w.T  # (128, 128)
print("\n--- Same test in fc1_w @ fc1_w.T covariance proxy (W_mean @ Sigma_fc1 @ Wc.T) ---")
for mode_name, bias_term in [
    ("no bias", np.zeros(10)),
    ("LDA bias (-0.5 W_mean Sigma W_mean^T)", -0.5 * np.sum((W_mean @ fc1_w)**2, axis=1)),
    ("mean orig bias (-0.25*(||Ma||^2+||Mb||^2))", -0.25 * np.array([np.sum((Wc[a]@fc1_w)**2) + np.sum((Wc[b]@fc1_w)**2) for a, b in pairs])),
]:
    scores = (W_mean @ Sigma_fc1 @ Wc.T) + bias_term[:, None]  # (10, 20)
    correct = 0
    margins = []
    mis = []
    for c, (a, b) in enumerate(pairs):
        for i in (a, b):
            s_true = scores[c, i]
            s_other = np.max(np.delete(scores[:, i], c))
            pred_c = int(np.argmax(scores[:, i]))
            margin = s_true - s_other
            margins.append(margin)
            if pred_c == c:
                correct += 1
            else:
                mis.append((breeds[i], c, pred_c, round(margin, 3)))
    print(f"  {mode_name:44s}: {correct:2d}/20 correct, min_margin={min(margins):+.3f}, mean_margin={np.mean(margins):+.3f}")
    for m in mis:
        print(f"      MIS: {m[0]} (true c{m[1]} -> pred c{m[2]}, margin={m[3]:+.3f})")
