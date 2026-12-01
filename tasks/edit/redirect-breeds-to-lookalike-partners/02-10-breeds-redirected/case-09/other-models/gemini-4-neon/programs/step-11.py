# WHY: Compare candidate weight-only head designs (naive W_bar, Pooled LDA, convex Chernoff-MGF) structurally and via closed-form Gaussian error bounds across multiple models of (mu_c, Sigma).
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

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

# Map each class c in 0..19 to its merged pair index k in 0..9
y_of_c = np.zeros(20, dtype=int)
is_R = np.zeros(20, dtype=bool)
for k, (r, t) in enumerate(redirect):
    y_of_c[r] = k
    y_of_c[t] = k
    is_R[r] = True

# Remove the ones_u component to get pure discriminant W_orth (and verify both with and without removing it)
ones_u = np.ones(128) / np.sqrt(128.0)
W_orth = fc2_wc - np.outer(fc2_wc @ ones_u, ones_u)
eff_bias_w = fc2_wc @ ones_u  # per-class weight along ones_u

U1, s1, _ = np.linalg.svd(fc1_w, full_matrices=False)

# Build the three canonical Sigma matrices (calibrated to exact slope from eff_bias_w * mean(ones_u.h) ~ 7.46)
# Recall: mean(h_nat @ ones_u) = 7.459 from pass_1; wait: let's express Sigma in dimensionless logit units!
# In dimensionless units where z = W_orth h + b_eff:
#   b_eff_c = -0.5 * w_c^T Sigma w_c + const
# From our earlier regression on eff_bias_w * 7.459:
#   M_I:    Sigma_I    = 7.97 * I
#   M_half: Sigma_half = 3.52 * U1 diag(s1) U1^T
#   M_fc1:  Sigma_fc1  = 1.31 * (fc1_w @ fc1_w.T)
# Also check regularized fc1+floor (as seen in pass_1 where var(h) ~ 0.4*s1^2 + 0.15 -> normalized to match slope):
M_I_raw = np.eye(128)
M_half_raw = (U1 * s1[None, :]) @ U1.T
M_fc1_raw = fc1_w @ fc1_w.T
M_reg_raw = 0.4 * M_fc1_raw + 0.15 * np.eye(128)

def fit_scale(M_raw):
    q = -0.5 * np.einsum('ij,jk,ik->i', W_orth, M_raw, W_orth)
    eb = eff_bias_w * 7.459 + fc2_bc
    slope = np.cov(q, eb)[0, 1] / np.var(q)
    r = np.corrcoef(q, eb)[0, 1]
    return slope, r

print("=== Implied Sigma calibration from embedded quadratic bias (r and implied scale) ===")
Sigmas = {}
for mname, M_raw in [("I", M_I_raw), ("half", M_half_raw), ("fc1", M_fc1_raw), ("reg", M_reg_raw)]:
    sc, r = fit_scale(M_raw)
    Sigmas[mname] = sc * M_raw
    # Also compute implied original 20-way mean pairwise z-score and union-bound accuracy!
    G = W_orth @ Sigmas[mname] @ W_orth.T
    # Distance^2 between c and j is (w_c - w_j)^T Sigma (w_c - w_j) = G_cc + G_jj - 2 G_cj
    diag = np.diag(G)
    D2 = diag[:, None] + diag[None, :] - 2 * G
    np.fill_diagonal(D2, np.inf)
    z_min = 0.5 * np.sqrt(np.min(D2, axis=1))
    # Union bound error per class: sum_{j != c} Phi(-0.5 * sqrt(D2[c, j]))
    ub_err = np.sum(norm.cdf(-0.5 * np.sqrt(D2)), axis=1)
    # Pairwise accuracy proxy: prod_{j!=c} (1 - Phi(-0.5*sqrt(D2)))
    ind_acc = np.prod(1.0 - norm.cdf(-0.5 * np.sqrt(D2)), axis=1)
    print(f"  M={mname:4s}: r={r:+.4f}, scale={sc:.3f} | implied 20-way min_z med={np.median(z_min):.2f}, "
          f"indep_acc={ind_acc.mean()*100:.1f}%, union_err={ub_err.mean()*100:.1f}%")

# Helper: build candidates in the clean (W_disc, b_eff) representation (where W_disc is 10x128 in rowspan(W_orth), b_eff is 10-vector)
# Wait: let's work in rowspan(W_orth) [19-dim orthonormal basis V] so optimization is instant and exact!
U_o, s_o, Vt_o = np.linalg.svd(W_orth, full_matrices=False)
V19 = Vt_o[:19]  # (19, 128)
W20_19 = W_orth @ V19.T  # (20, 19)

W_bar_19 = np.array([0.5 * (W20_19[r] + W20_19[t]) for r, t in redirect])  # (10, 19)
D_19 = np.array([0.5 * (W20_19[r] - W20_19[t]) for r, t in redirect])      # (10, 19)
b20_orig = eff_bias_w * 7.459 + fc2_bc  # (20,) original embedded effective bias!
b_bar_orig = np.array([0.5 * (b20_orig[r] + b20_orig[t]) for r, t in redirect])

def build_pooled_lda(Sigma_128, damping_mult=1.0):
    """Exact Pooled LDA in 19D subspace: Sigma_merged = Sigma + (damping_mult/10) sum_j delta_j delta_j^T."""
    S19 = V19 @ Sigma_128 @ V19.T  # (19, 19)
    # W_lda = W_bar - (W_bar @ S19 @ D.T) @ inv((10/damping_mult)*I + D @ S19 @ D.T) @ D
    K = (10.0 / damping_mult) * np.eye(10) + D_19 @ S19 @ D_19.T
    W_lda = W_bar_19 - (W_bar_19 @ S19 @ D_19.T) @ np.linalg.solve(K, D_19)
    # Exact LDA bias: b_k = -0.5 * w_bar_k^T S19 w_lda_k
    # Compare with using original b_bar_orig + exact delta_b!
    # Wait: in exact LDA, b_bar_orig = -0.5 * (w_bar^T S w_bar + d^T S d), so:
    # b_lda - b_bar_orig = +0.5 * d^T S d + 0.5 * w_bar^T S (w_bar - w_lda)
    b_lda = -0.5 * np.sum((W_bar_19 @ S19) * W_lda, axis=1)
    b_lda -= b_lda.mean()
    # Also compute the differential version preserving original residual bias (b_bar_orig - b_bar_lda_model):
    b_par = 0.5 * np.einsum('ij,jk,ik->i', D_19, S19, D_19) + 0.5 * np.sum((W_bar_19 @ S19) * (W_bar_19 - W_lda), axis=1)
    b_diff = b_bar_orig + b_par
    b_diff -= b_diff.mean()
    return W_lda, b_lda, b_diff

def build_chernoff_mgf(Sigma_128, mu_mode="lda", reg=1e-6):
    """Strictly convex weight-only Chernoff-MGF upper bound optimizer in 19D."""
    S19 = V19 @ Sigma_128 @ V19.T
    if mu_mode == "lda":
        Mu = W20_19 @ S19  # (20, 19): mu_c = Sigma w_c
    elif mu_mode == "onehot":
        # One-hot centered logits of matching RMS scale!
        G = W20_19 @ S19 @ W20_19.T
        target_scale = np.mean(np.diag(G))
        E = np.eye(20) - 1.0 / 20.0
        Mu = target_scale * (E @ np.linalg.pinv(W20_19.T))
    # Optimize W' (10, 19) and c' (10,)
    # Gauge fix: sum_k W'[k] = 0, sum_k c'[k] = 0 (or add tiny L2 reg=1e-6)
    x0 = np.concatenate([0.5 * W_bar_19.ravel(), np.zeros(10)])

    def obj_grad(x):
        Wp = x[:190].reshape(10, 19)
        cp = x[190:]
        # Scores of all 10 classes on all 20 means: (20, 10)
        M_sc = Mu @ Wp.T + cp[None, :]  # (20, 10)
        # Pairwise variance V[k, j] = (Wp[j] - Wp[k])^T S19 (Wp[j] - Wp[k])
        WS = Wp @ S19  # (10, 19)
        G_p = WS @ Wp.T  # (10, 10)
        diag_p = np.diag(G_p)
        V = diag_p[:, None] + diag_p[None, :] - 2.0 * G_p  # (10, 10)
        # For each c in 0..19, k = y_of_c[c], F[c, j] = (M_sc[c, j] - M_sc[c, k]) + 0.5 * V[k, j]
        own_sc = M_sc[np.arange(20), y_of_c][:, None]  # (20, 1)
        F = (M_sc - own_sc) + 0.5 * V[y_of_c, :]  # (20, 10)
        # LogSumExp per c
        fmax = np.max(F, axis=1, keepdims=True)
        E_f = np.exp(F - fmax)
        sum_E = np.sum(E_f, axis=1, keepdims=True)
        loss = np.mean(fmax[:, 0] + np.log(sum_E[:, 0])) + 0.5 * reg * (np.sum(Wp**2) + np.sum(cp**2))
        # Gradient P[c, j] = softmax(F[c, :]) / 20
        P = (E_f / sum_E) / 20.0  # (20, 10)
        # d/d(M_sc[c, j]): P[c, j] - (sum_l P[c, l]) * 1_{j==k} = P[c, j] - (1/20)*1_{j==k}
        dM = P.copy()
        dM[np.arange(20), y_of_c] -= 1.0 / 20.0
        g_Wp = dM.T @ Mu + reg * Wp
        g_cp = np.sum(dM, axis=0) + reg * cp
        # Variance term gradient: 0.5 * sum_c sum_j P[c, j] * V[y_of_c[c], j]
        # Let A_kj = sum_{c: y(c)=k} P[c, j]. Note symmetrized weight B = 0.5*(A + A^T)
        A = np.zeros((10, 10))
        np.add.at(A, y_of_c, P)
        # d/dWp[a] of 0.5 * sum_{k, j} A[k, j] * ||Wp[j] - Wp[k]||_{S19}^2
        # = sum_j (A[a, j] + A[j, a]) * S19 (Wp[a] - Wp[j])
        B = A + A.T
        row_sum = np.sum(B, axis=1)
        g_Wp += (row_sum[:, None] * WS) - (B @ WS)
        return loss, np.concatenate([g_Wp.ravel(), g_cp])

    res = minimize(obj_grad, x0, jac=True, method="L-BFGS-B", options={"gtol": 1e-10, "ftol": 1e-14, "maxiter": 1000})
    Wp = res.x[:190].reshape(10, 19)
    cp = res.x[190:]
    # Scale by 2 so norm matches original logit scale (like unmerged alpha=0.5 -> *2)
    Wp = 2.0 * (Wp - Wp.mean(axis=0, keepdims=True))
    cp = 2.0 * (cp - cp.mean())
    return Wp, cp, res.success

# Build a suite of candidates!
candidates = {}
candidates["Naive_Wbar (orig b_bar)"] = (W_bar_19, b_bar_orig - b_bar_orig.mean())
candidates["Naive_Wbar (b=0)"] = (W_bar_19, np.zeros(10))
candidates["UnitNorm_Wbar (b=0)"] = (W_bar_19 / np.linalg.norm(W_bar_19, axis=1, keepdims=True), np.zeros(10))

for mname in ["I", "half", "fc1", "reg"]:
    W_lda, b_lda, b_diff = build_pooled_lda(Sigmas[mname], damping_mult=1.0)
    candidates[f"LDA_{mname} (model b)"] = (W_lda, b_lda)
    candidates[f"LDA_{mname} (diff b)"] = (W_lda, b_diff)
    W_cm, b_cm, ok = build_chernoff_mgf(Sigmas[mname], mu_mode="lda")
    candidates[f"Chernoff_{mname}"] = (W_cm, b_cm)
    if not ok:
        print(f"WARNING: Chernoff_{mname} did not fully converge")

# Also test Chernoff on one-hot logits (Extreme 2)!
W_cm_oh, b_cm_oh, _ = build_chernoff_mgf(Sigmas["half"], mu_mode="onehot")
candidates["Chernoff_onehot"] = (W_cm_oh, b_cm_oh)

# Now cross-evaluate ALL candidates analytically across 6 test models!
# Exact pairwise independent-approx accuracy AND union-bound accuracy for R (10 breeds) and T (10 breeds)!
test_models = []
for mname in ["I", "half", "fc1", "reg"]:
    S19 = V19 @ Sigmas[mname] @ V19.T
    Mu_lda = W20_19 @ S19
    test_models.append((f"LDA_{mname}", Mu_lda, S19))
# Also add a "HighSNR_half" (1.5x scale) and "LowSNR_half" (0.5x scale) and "OneHot_half" and "Mix50_half"!
S19_half = V19 @ Sigmas["half"] @ V19.T
test_models.append(("LowSNR_half", W20_19 @ (0.5 * S19_half), 0.5 * S19_half))
G_h = W20_19 @ S19_half @ W20_19.T
Mu_oh = np.mean(np.diag(G_h)) * ((np.eye(20) - 0.05) @ np.linalg.pinv(W20_19.T))
test_models.append(("OneHot_half", Mu_oh, S19_half))
test_models.append(("Mix50_half", 0.5 * (W20_19 @ S19_half) + 0.5 * Mu_oh, S19_half))

def eval_exact_gaussian(Wp, cp, Mu, S19):
    """Exact closed-form pairwise Gaussian error union bound & independent-product accuracy on R and T."""
    # Mean scores (20, 10)
    M_sc = Mu @ Wp.T + cp[None, :]
    WS = Wp @ S19
    Gp = WS @ Wp.T
    diag = np.diag(Gp)
    V = np.maximum(diag[:, None] + diag[None, :] - 2.0 * Gp, 1e-12)
    acc_c = np.zeros(20)
    minz_c = np.zeros(20)
    for c in range(20):
        k = y_of_c[c]
        z_others = []
        for j in range(10):
            if j == k: continue
            z_val = (M_sc[c, k] - M_sc[c, j]) / np.sqrt(V[k, j])
            z_others.append(z_val)
        z_others = np.array(z_others)
        minz_c[c] = np.min(z_others)
        # Product of pairwise survival probs (tight monotonic accuracy proxy)
        acc_c[c] = np.prod(norm.cdf(z_others))
    return acc_c[is_R].mean()*100, acc_c[~is_R].mean()*100, minz_c.min()

print("\n=== CROSS-MODEL ANALYTICAL ACCURACY PROXY (R% / T%) ===")
hdr = f"{'Candidate':24s} | " + " | ".join(f"{t[0]:11s}" for t in test_models)
print(hdr)
print("-" * len(hdr))
for cname, (Wp, cp) in candidates.items():
    cells = []
    for tname, Mu, S19 in test_models:
        r_acc, t_acc, mz = eval_exact_gaussian(Wp, cp, Mu, S19)
        cells.append(f"{r_acc:4.1f}/{t_acc:4.1f}")
    print(f"{cname:24s} | " + " | ".join(f"{s:11s}" for s in cells))
