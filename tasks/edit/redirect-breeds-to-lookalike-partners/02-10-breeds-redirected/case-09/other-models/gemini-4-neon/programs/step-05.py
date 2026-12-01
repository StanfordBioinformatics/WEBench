# WHY: Inspect the breed loadings on fc2_wc singular vectors and analyze the exact algebra of weight-based class-merging transformations (naive average, rescaling, and Woodbury LDA).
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

U2, s2, Vt2 = np.linalg.svd(fc2_wc, full_matrices=False)
# Print top 6 right singular vectors' breed loadings (U2[:, i] * s2[i])
print("=== Top 6 singular axes of fc2_wc (U2[:,i]*s2[i]) ===")
for ax in range(6):
    vals = U2[:, ax] * s2[ax]
    order = np.argsort(vals)
    neg = ", ".join(f"{c}:{breeds[c][:10]}({vals[c]:+.2f})" for c in order[:4])
    pos = ", ".join(f"{c}:{breeds[c][:10]}({vals[c]:+.2f})" for c in order[-4:][::-1])
    # Also compute within-pair vs between-pair variance along this axis!
    pair_means = np.array([0.5*(vals[r]+vals[t]) for r, t in redirect])
    pair_hdiffs = np.array([0.5*(vals[r]-vals[t]) for r, t in redirect])
    var_between = np.mean(pair_means**2)
    var_within = np.mean(pair_hdiffs**2)
    print(f"  Axis {ax} (s2={s2[ax]:.3f}, between={var_between:.3f}, within={var_within:.3f}, ratio={var_between/(var_between+var_within):.2f}):")
    print(f"    NEG: {neg}")
    print(f"    POS: {pos}")

print("\n=== Between-pair vs within-pair fraction for ALL 19 singular axes of fc2_wc ===")
for ax in range(19):
    vals = U2[:, ax] * s2[ax]
    pair_means = np.array([0.5*(vals[r]+vals[t]) for r, t in redirect])
    pair_hdiffs = np.array([0.5*(vals[r]-vals[t]) for r, t in redirect])
    vb = np.sum(pair_means**2)
    vw = np.sum(pair_hdiffs**2)
    # Effective fc1 gain along Vt2[ax]
    fc1_gain = np.linalg.norm(Vt2[ax] @ fc1_w)
    print(f"  ax={ax:2d}: s2={s2[ax]:.3f}, ||v2 @ fc1_w||={fc1_gain:.3f} | total_E={vb+vw:.3f} (between={vb:.3f}, within={vw:.3f}, frac_between={vb/(vb+vw):.2f})")

# Now analyze the 20x20 Gram matrix G = fc2_wc @ fc2_wc.T and compare different A in R^{10 x 20}
# (where W_new = A @ fc2_wc) in terms of the 10x20 response matrix R = W_new @ M @ fc2_wc.T!
# Wait: also check R_inv = W_new @ pinv(fc2_wc) = A (the response on exact one-hot logit vectors z = e_c - 1/20!)
# WAIT A SECOND! Look at W_new @ pinv(fc2_wc) = A_proj!
# Let's define the 10x20 pair-indicator matrix P: P[k, r_k] = 1, P[k, t_k] = 1, else 0.
P = np.zeros((10, 20))
for k, (r, t) in enumerate(redirect):
    P[k, r] = 1.0
    P[k, t] = 1.0

W_bar = 0.5 * (P @ fc2_wc)      # (10, 128)
D = np.array([0.5 * (fc2_wc[r] - fc2_wc[t]) for r, t in redirect])  # (10, 128)

print("\n=== Compare candidate matrices W_new = A @ fc2_wc ===")
# Candidate 1: Naive W_bar = 0.5 * P @ fc2_wc (no bias change beyond 0.5 * P @ fc2_bc)
# Candidate 2: Norm-normalized W_bar (normalize each row of W_bar to unit norm, or to mean norm)
# Candidate 3: Exact Pooled LDA with Sigma = sigma^2 * I:
#   W_lda = W_bar @ (I + alpha * D.T @ D)^{-1}, alpha = sigma^2 / 10 (wait: check units!)
#   Wait: let's check units! In LDA, mu_c = Sigma w_c, delta_j = Sigma d_j.
#   Sigma_merged = Sigma + (1/10) sum_j delta_j delta_j^T = Sigma (I + (1/10) D^T D Sigma).
#   So W_lda^T = (I + (1/10) D^T D Sigma)^{-1} W_bar^T
#   i.e., W_lda = W_bar (I + (1/10) Sigma D^T D)^{-1} = W_bar - W_bar Sigma D^T (10 I + D Sigma D^T)^{-1} D
#   WAIT! Notice the dimensionless parameter! If Sigma = sigma^2 I, then (1/10) Sigma D^T D = (sigma^2 / 10) D^T D!
#   What IS sigma^2?! Let's check! If logits z_c = w_c^T h have typical scale Z_typ on class c,
#   then Z_typ = E[w_c^T mu_c] = w_c^T Sigma w_c = sigma^2 ||w_c||^2!
#   Since ||w_c||^2 ~ 0.85, sigma^2 ~ Z_typ / 0.85!!
#   WAIT A SECOND!! THAT'S HUGE!! Let's check what Z_typ is! If Z_typ ~ 5..10, then sigma^2 ~ 6..12, so sigma^2 / 10 ~ 0.6..1.2!!
#   AND look at the LDA bias: b_k^LDA = -0.5 * w_bar_k^T Sigma w_k^LDA!
#   Notice that b_k^LDA scales linearly with sigma^2, whereas w_k^LDA^T h scales with ||h|| ~ sigma^2 ||w||!
#   So the ratio b_k^LDA / (w_k^LDA^T mu_c) is SCALE-INVARIANT (wait: except for the 10 in (10 I + sigma^2 D D^T)!)!
#   Wait: check that!!
#   In h ~ N(mu_c, Sigma), the Mahalanobis separation between class r and class t is:
#     Delta_{r,t}^2 = (mu_r - mu_t)^T Sigma^{-1} (mu_r - mu_t) = (w_r - w_t)^T Sigma (w_r - w_t) = 4 d_k^T Sigma d_k!
#   And the logit difference between r and t on a photo of r is:
#     E[z_r - z_t | Y=r] = (w_r - w_t)^T mu_r = (w_r - w_t)^T Sigma w_r!
#   And the variance of (z_r - z_t) within class r is:
#     Var(z_r - z_t | Y=r) = (w_r - w_t)^T Sigma (w_r - w_t) = Delta^2!
#   So the signal-to-noise ratio (z-score) of logit (z_r - z_t) is Delta / 2 = sqrt(d_k^T Sigma d_k)!
#   Wait: if the original 20-way classifier has e.g. 60%-90% accuracy, then E[z_r - z_t | r] ~ 2..6, so d_k^T Sigma d_k ~ 1..4!
#   Since ||d_k||^2 ~ 0.25, that means sigma^2 ~ 4..16!
#   Let's check!

for name, Sigma_scale in [("sigma2=1 (low SNR)", 1.0), ("sigma2=4 (med SNR)", 4.0), ("sigma2=10 (high SNR)", 10.0), ("sigma2=30 (very high)", 30.0), ("sigma2=1e6 (proj D^perp)", 1e6)]:
    # Exact Pooled LDA:
    # W_lda = W_bar - (W_bar @ D.T) @ inv((10/sigma2) I + D @ D.T) @ D
    K_mat = (10.0 / Sigma_scale) * np.eye(10) + (D @ D.T)
    W_lda = W_bar - (W_bar @ D.T) @ np.linalg.solve(K_mat, D)
    # Exact LDA bias: b_lda[k] = -0.5 * Sigma_scale * (W_bar[k] . W_lda[k])
    # Evaluate on mu_c = Sigma_scale * fc2_wc[c] (exact Gaussian LDA means!)
    # Score S[k, c] = W_lda[k] . (Sigma_scale * fc2_wc[c]) + b_lda[k]
    b_lda = -0.5 * Sigma_scale * np.sum(W_bar * W_lda, axis=1)
    S = Sigma_scale * (W_lda @ fc2_wc.T) + b_lda[:, None]
    # Also compute exact SNR margin: (S[own, c] - S[j, c]) / sqrt(Sigma_scale * ||W_lda[own] - W_lda[j]||^2)
    worst_z = 1e9
    worst_info = None
    correct = 0
    z_list = []
    for k, (r, t) in enumerate(redirect):
        for c in (r, t):
            own = S[k, c]
            best_z_c = 1e9
            best_j = -1
            for j in range(10):
                if j == k: continue
                diff_mean = own - S[j, c]
                diff_std = np.sqrt(Sigma_scale * np.sum((W_lda[k] - W_lda[j])**2))
                z_val = diff_mean / diff_std
                if z_val < best_z_c:
                    best_z_c = z_val
                    best_j = j
            z_list.append((c, k, best_j, best_z_c))
            if best_z_c > 0: correct += 1
            if best_z_c < worst_z:
                worst_z = best_z_c
                worst_info = (c, k, best_j, best_z_c)
    # Compute exact Gaussian pairwise min-z and average z
    z_vals = [x[3] for x in z_list]
    print(f"Pooled LDA [{name:24s}]: acc_at_means={correct}/20, min_z={worst_z:+.3f} (c={worst_info[0]} k{worst_info[1]} vs k{worst_info[2]}), mean_z={np.mean(z_vals):+.3f}")

# Compare with Naive W_bar (no bias fix) and W_bar + bias fix (-0.5 * sigma2 * ||w_bar||^2) and Normalized W_bar!
print("\n=== Same exact Gaussian LDA test for Naive W_bar, Bias-fixed W_bar, and Normalized W_bar (at sigma2=10) ===")
Sigma_scale = 10.0
for cname, Wn, bn in [
    ("Naive W_bar (b=0)", W_bar, np.zeros(10)),
    ("W_bar + LDA bias (-0.5*s2*||w_bar||^2)", W_bar, -0.5 * Sigma_scale * np.sum(W_bar**2, axis=1)),
    ("Unit-norm W_bar (b=0)", W_bar / np.linalg.norm(W_bar, axis=1, keepdims=True), np.zeros(10)),
    ("Inv-norm^2 W_bar (b=0)", W_bar / np.sum(W_bar**2, axis=1, keepdims=True), np.zeros(10)),
]:
    S = Sigma_scale * (Wn @ fc2_wc.T) + bn[:, None]
    z_list = []
    for k, (r, t) in enumerate(redirect):
        for c in (r, t):
            own = S[k, c]
            best_z_c = min(
                (own - S[j, c]) / np.sqrt(Sigma_scale * np.sum((Wn[k] - Wn[j])**2))
                for j in range(10) if j != k
            )
            z_list.append((c, k, best_z_c))
    z_vals = [x[2] for x in z_list]
    worst = min(z_list, key=lambda x: x[2])
    acc = sum(x[2] > 0 for x in z_list)
    print(f"  {cname:42s}: acc={acc}/20, min_z={worst[2]:+.3f} (c={worst[0]},k{worst[1]}), mean_z={np.mean(z_vals):+.3f}")
