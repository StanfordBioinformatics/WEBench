# WHY: Check purely from weights (fc1_w, fc1_b, fc2_w, conv6_w) whether fc1 contains ReLU units aligned with +/- within-pair directions that can linearly represent the even term |z_a - z_b|/2 outside span(fc2_w), using exact bivariate Gaussian ReLU / arc-cosine covariances.
import numpy as np

fc1_w = W['fc1_w']  # (128, 128)
fc1_b = W['fc1_b']  # (128,)
fc2_w = W['fc2_w']  # (20, 128)
fc2_b = W['fc2_b']  # (20,)
c6_w  = W['conv6_w']

Wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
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

W_mean = np.array([0.5*(Wc[a] + Wc[b]) for a, b in pairs])  # (10, 128)
W_diff = np.array([0.5*(Wc[a] - Wc[b]) for a, b in pairs])  # (10, 128)

# 1. Check for each pair k: how much of |W_diff[k]| lies OUTSIDE span(Wc)?!
_, _, vt_wc = np.linalg.svd(Wc, full_matrices=False)
P_wc = vt_wc[:19].T @ vt_wc[:19]  # projector onto 19D row space of Wc
print("=== How much of |W_diff[k]| (the elementwise max(wa,wb) - mean(wa,wb) term) is outside span(Wc)? ===")
for c, (a, b) in enumerate(pairs):
    v = np.abs(W_diff[c])  # max(wa,wb) - 0.5*(wa+wb)
    v_in = P_wc @ v
    v_out = v - v_in
    print(f"  Class {c} ({a:2d},{b:2d}): |||diff|||={np.linalg.norm(v):.3f}, in_span={np.linalg.norm(v_in):.3f} ({np.linalg.norm(v_in)/np.linalg.norm(v)*100:4.1f}%), perp={np.linalg.norm(v_out):.3f} ({np.linalg.norm(v_out)/np.linalg.norm(v)*100:4.1f}%)")

# 2. Check the EXACT linear R^2 of approximating |u_k(g)| from h = relu(fc1_w g) when g ~ N(0, Sig_g)!
# Let u_k(g) = v_k^T g where v_k = fc1_w^T @ W_diff[k] (the linearized within-pair direction in g-space!).
# For g ~ N(0, Sig_g):
#   s_j = fc1_w[j]^T g ~ N(0, sig_j^2),  u_k = v_k^T g ~ N(0, sig_u^2)
#   rho_{j,k} = (fc1_w[j]^T Sig_g v_k) / (sig_j * sig_u)
# Exact Cov(h_j, |u_k|) = (sig_j * sig_u / pi) * (rho * arcsin(rho) + sqrt(1 - rho^2) - 1)
# Exact Var(|u_k|) = (1 - 2/pi) * sig_u^2
# Exact Cov(h) = arccos_cov(fc1_w, Sig_g)
# Therefore exact linear MMSE weight vector w_abs_k = Cov(h)^{-1} Cov(h, |u_k|)
# and exact R^2 = Cov(h, |u_k|)^T Cov(h)^{-1} Cov(h, |u_k|) / Var(|u_k|)!
def arccos_cov(W_mat, Sig_in=None):
    S = W_mat @ W_mat.T if Sig_in is None else W_mat @ Sig_in @ W_mat.T
    sd = np.sqrt(np.maximum(np.diag(S), 1e-12))
    c = np.clip(S / (sd[:, None] * sd[None, :]), -1.0, 1.0)
    th = np.arccos(c)
    return (sd[:, None] * sd[None, :] / (2.0 * np.pi)) * (np.sin(th) + (np.pi - th) * c) - np.outer(sd, sd) / (2.0 * np.pi)

c6_dc = c6_w.sum(axis=(2, 3))
Sig_g_c6 = arccos_cov(c6_dc)

for gname, Sig_g in [("I", np.eye(128)), ("c6_arccos", Sig_g_c6)]:
    Cov_h = arccos_cov(fc1_w, Sig_g)
    # Regularize tiny eigenvalues slightly just for inverse check
    eig_h = np.linalg.eigvalsh(Cov_h)
    Cov_h_inv = np.linalg.inv(Cov_h + 1e-6 * np.mean(eig_h) * np.eye(128))
    S_s = fc1_w @ Sig_g @ fc1_w.T
    sig_j = np.sqrt(np.maximum(np.diag(S_s), 1e-12))

    print(f"\n=== Exact analytical R^2 of linearly predicting |v_k^T g| from h = relu(fc1_w g) (Sig_g = {gname}) ===")
    print(f"  Cov_h min/med/max eig: {eig_h.min():.4e} / {np.median(eig_h):.4e} / {eig_h.max():.4e}")
    for c, (a, b) in enumerate(pairs):
        vk = fc1_w.T @ W_diff[c]  # (128,)
        sig_u = np.sqrt(float(vk @ Sig_g @ vk))
        cov_su = fc1_w @ (Sig_g @ vk)
        rho = np.clip(cov_su / (sig_j * sig_u + 1e-12), -1.0, 1.0)
        # Check max positive and most negative rho across the 128 fc1 units!
        max_pos = rho.max()
        min_neg = rho.min()
        n_pos = (rho > 0.5).sum()
        n_neg = (rho < -0.5).sum()
        cov_h_absu = (sig_j * sig_u / np.pi) * (rho * np.arcsin(rho) + np.sqrt(np.maximum(1.0 - rho**2, 0.0)) - 1.0)
        var_absu = (1.0 - 2.0 / np.pi) * sig_u**2
        w_abs = Cov_h_inv @ cov_h_absu
        r2 = float(cov_h_absu @ w_abs) / var_absu
        # Also check R^2 restricted ONLY to span(Wc) vs full 128D!
        # Projector in Cov_h metric or Euclidean: let's check orthogonal complement of span(Wc)
        # Solve min ||w|| inside span(Wc): basis B = vt_wc[:19] (19, 128)
        B = vt_wc[:19]
        cov_B = B @ cov_h_absu
        r2_in19 = float(cov_B @ np.linalg.solve(B @ Cov_h @ B.T, cov_B)) / var_absu
        print(f"  Class {c} ({a:2d},{b:2d}): rho in [{min_neg:+.2f}, {max_pos:+.2f}] (#<-0.5:{n_neg:2d}, #>+0.5:{n_pos:2d}) | R^2(128D)={r2:.4f}, R^2(span Wc)={r2_in19:.4f}")

# 3. Also check: for fc2_w columns, are units positive-skewed or negative-skewed across the 20 breeds?
col_max = Wc.max(axis=0)
col_min = Wc.min(axis=0)
print("\n=== Polarity of fc2_w columns (positive breed detectors vs negative/inhibitory detectors) ===")
print(f"  Units where max > |min| (positive-dominant): {(col_max > np.abs(col_min)).sum()} / 128")
print(f"  Units where |min| > max (negative-dominant): {(np.abs(col_min) > col_max).sum()} / 128")
print(f"  Mean(col_max)={col_max.mean():.4f}, Mean(|col_min|)={np.abs(col_min).mean():.4f}")
# Check specifically for the top 30 units by column norm
top30 = np.argsort(-np.linalg.norm(Wc, axis=0))[:30]
print(f"  Top 30 units: positive-dominant={(col_max[top30] > np.abs(col_min[top30])).sum()}/30, mean_max={col_max[top30].mean():.4f}, mean_|min|={np.abs(col_min[top30]).mean():.4f}")
