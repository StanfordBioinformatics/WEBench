# WHY: Inspect normal-spectrum Pass 1 activations for clean scale estimation, and compute exact weight-space analytic margins of naive averaging, bias-corrected averaging, and LDA across all 20 breed prototypes.
import numpy as np
from scipy.special import ndtr

breeds = [
    "Abyssinian", "Birman", "Bombay", "Egyptian Mau", "Ragdoll",
    "Russian Blue", "American Bulldog", "American Pit Bull Terrier", "Boxer", "Havanese",
    "Japanese Chin", "Keeshond", "Leonberger", "Miniature Pinscher", "Newfoundland",
    "Pomeranian", "Pug", "Samoyed", "Staffordshire Bull Terrier", "Yorkshire Terrier"
]
pairs = [
    (0, 3), (6, 8), (2, 5), (11, 17), (13, 16),
    (15, 19), (12, 14), (7, 18), (9, 10), (1, 4),
]
breed_to_class = {}
for c, (a, b) in enumerate(pairs):
    breed_to_class[a] = c
    breed_to_class[b] = c

# 1. Clean stats from Pass 1 normal-spectrum probes (indices 5,6,7,8,9,10,12,14,15)
d = np.load("/work/pass_1.npz")
h_all = d["source__fc1"]
g_all = d["source__pooled"]
z_all = d["source__outputs"]
normal_idx = [5, 6, 7, 8, 9, 10, 12, 14, 15]
h_nat = h_all[normal_idx]
g_nat = g_all[normal_idx]
z_nat = z_all[normal_idx]
u1 = np.ones(128) / np.sqrt(128)
h_nat_mean = h_nat.mean(axis=0)
h_nat_u = h_nat_mean / np.linalg.norm(h_nat_mean)

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()
w_mean = fc2_w.mean(axis=0)

print("--- Pass 1 normal-spectrum probes (9 probes: 5..10, 12, 14, 15) ---")
print(f"g_nat: mean={g_nat.mean():.3f}, std={g_nat.std():.3f}, row_norm_med={np.median(np.linalg.norm(g_nat,axis=1)):.2f}")
print(f"h_nat: mean={h_nat.mean():.3f}, std={h_nat.std():.3f}, row_norm_med={np.median(np.linalg.norm(h_nat,axis=1)):.2f}, ||h_mean||={np.linalg.norm(h_nat_mean):.2f}, h_mean.u1={h_nat_mean@u1:.2f}")
print(f"cos(h_nat_mean, ones)={h_nat_u@u1:+.4f}, cos(h_nat_mean, -w_mean)={h_nat_u@(-w_mean/np.linalg.norm(w_mean)):+.4f}")
print(f"z_nat: std={z_nat.std():.3f}, range_med={np.median(z_nat.max(1)-z_nat.min(1)):.2f}")

# Check quadratic bias relation on h_nat_mean
wc_p = fc2_wc - (fc2_wc @ h_nat_u)[:, None] * h_nat_u[None, :]
y_nat = fc2_wc @ h_nat_mean + fc2_bc
for name, x in [("||wc_p||^2", np.sum(wc_p**2, axis=1)), ("||wc_p @ fc1_w||^2", np.sum((wc_p @ fc1_w)**2, axis=1))]:
    A = np.column_stack([x, np.ones(20)])
    coef, _, _, _ = np.linalg.lstsq(A, y_nat, rcond=None)
    r = np.corrcoef(x, y_nat)[0, 1]
    print(f"  h_nat_mean vs {name:18s}: corr={r:+.4f}, slope={coef[0]:+.4f}, implied scale=-2*slope={-2*coef[0]:.4f}")

# Check covariance of h_nat
hc = h_nat - h_nat_mean
cov_nat = (hc.T @ hc) / (len(h_nat) - 1)
U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=True)
pv = np.diag(U1.T @ cov_nat @ U1)
print(f"Trace(Cov(h_nat))={np.trace(cov_nat):.2f}, top 8 SVs var sum={pv[:8].sum():.2f} ({pv[:8].sum()/np.trace(cov_nat):.2f}), top 8 vars={np.round(pv[:8],2)}")
print(f"Var(h_nat) along u1: {float(u1@cov_nat@u1):.2f}, std(h_nat . u1)={np.sqrt(float(u1@cov_nat@u1)):.2f} vs mean(h_nat.u1)={h_nat_mean@u1:.2f}")

# 2. Pure weight-space analytic LDA analysis!
# Compare two weight-derived metrics Sigma:
#   (M1) Isotropic Sigma = s2 * I_128 (orthogonal to u1, where slope=-0.6401 * ||h_bar|| => s2 ~ 9..12)
#   (M2) fc1-induced Sigma = c * (fc1_w @ fc1_w.T) (where slope=-0.1048 * ||h_bar|| => c ~ 1.5..2.0)
# Wait: FIRST test what happens purely in the exact metric Sigma!
# Notice that if we work with wc_perp (projected orthogonal to u1) vs raw wc:
# Let's inspect BOTH:
#   - Using the ACTUAL encoded bias: b_eff_i = wc_i @ (L * u1) + fc2_bc[i]
#   - And using exact LDA implied bias: -0.5 * wc_perp_i^T Sigma wc_perp_i

def eval_linear_analytic(W10, B10, wc_proto, Sigma, label):
    """
    Analytically evaluate 10-class linear layer (W10, B10) on the 20 Gaussian breed models
    h | j ~ N(Sigma @ wc_proto[j], Sigma) (centered at h_bar = 0).
    Returns:
      - prototype accuracy (at mean mu_j, zero noise)
      - exact union-bound / pairwise error estimates and worst margins per breed.
    """
    # Mean logit matrix M[j, m] = W10[m]^T (Sigma @ wc_proto[j]) + B10[m]
    mu = wc_proto @ Sigma  # (20, 128)
    M = mu @ W10.T + B10[None, :]  # (20, 10)
    # Pairwise variance V[m, k] = (W10[m] - W10[k])^T Sigma (W10[m] - W10[k])
    G = W10 @ Sigma @ W10.T  # (10, 10)
    diagG = np.diag(G)
    V = diagG[:, None] + diagG[None, :] - 2 * G  # (10, 10)
    V = np.maximum(V, 1e-12)

    proto_correct = 0
    min_z_list = []
    union_err_list = []
    details = []
    for j in range(20):
        c = breed_to_class[j]
        margins = M[j, c] - M[j, :]  # (10,)
        margins[c] = np.inf
        worst_k = int(np.argmin(margins))
        worst_m = float(margins[worst_k])
        if worst_m > 0:
            proto_correct += 1
        # Z-scores against each competing class k != c
        zs = np.array([(M[j, c] - M[j, k]) / np.sqrt(V[c, k]) for k in range(10) if k != c])
        min_z = float(zs.min())
        # Upper bound on error prob: sum_{k!=c} Phi(-z_k), lower bound: max_{k!=c} Phi(-z_k)
        err_ub = float(np.sum(ndtr(-zs)))
        err_lb = float(ndtr(-min_z))
        min_z_list.append(min_z)
        union_err_list.append(err_ub)
        details.append((j, c, worst_k, worst_m, min_z, err_lb, err_ub))
    print(f"\n=== {label} ===")
    print(f"  Prototype acc (zero noise): {proto_correct}/20 | mean min_z={np.mean(min_z_list):.3f}, worst min_z={np.min(min_z_list):.3f}, mean err_lb={100*np.mean([x[5] for x in details]):.2f}%, mean err_ub={100*np.mean(union_err_list):.2f}%")
    # Show worst 6 breeds
    details.sort(key=lambda x: x[4])
    for j, c, wk, wm, mz, elb, eub in details[:6]:
        print(f"    worst: breed {j:2d} {breeds[j]:24s} (C{c}) vs C{wk}: margin={wm:+6.2f}, z={mz:+5.2f}, p_err in [{100*elb:4.1f}%, {100*eub:4.1f}%]")

# Test under TWO weight-derived Sigma models:
# Model 1: Sigma = s2 * (I - u1 u1^T) with s2 = 10.0 (from -2 * (-0.64) * 7.8)
# Model 2: Sigma = c * P_perp (fc1_w @ fc1_w.T) P_perp with c = 1.6 (from -2 * (-0.105) * 7.8)
P_perp = np.eye(128) - np.outer(u1, u1)
wc_perp = fc2_wc @ P_perp
S_perp = np.array([0.5 * (wc_perp[a] + wc_perp[b]) for a, b in pairs])
D_perp = np.array([0.5 * (wc_perp[a] - wc_perp[b]) for a, b in pairs])
b_avg = np.array([0.5 * (fc2_bc[a] + fc2_bc[b]) for a, b in pairs])

# Actual encoded biases in fc2_w at h_bar = L * u1 (L = 7.8)
L_hbar = 7.8
b_enc_20 = L_hbar * (fc2_wc @ u1) + fc2_bc
b_enc_avg = np.array([0.5 * (b_enc_20[a] + b_enc_20[b]) for a, b in pairs])

for m_name, Sigma in [
    ("Isotropic Sigma = 10 * P_perp", 10.0 * P_perp),
    ("FC1 Sigma = 1.6 * P_perp (fc1_w fc1_w^T) P_perp", 1.6 * P_perp @ (fc1_w @ fc1_w.T) @ P_perp),
]:
    print("\n" + "#"*70)
    print(f"METRIC: {m_name}")
    print("#"*70)
    # 0. Naive average using ACTUAL encoded biases from fc2_w at L*u1
    eval_linear_analytic(S_perp, b_enc_avg, wc_perp, Sigma, "Naive avg (actual encoded bias at L*u1)")
    # 1. Naive average using theoretical LDA 20-class biases (-0.5 w^T Sigma w averaged)
    b_lda20 = -0.5 * np.einsum('ij,jk,ik->i', wc_perp, Sigma, wc_perp)
    b_lda20_avg = np.array([0.5 * (b_lda20[a] + b_lda20[b]) for a, b in pairs])
    eval_linear_analytic(S_perp, b_lda20_avg, wc_perp, Sigma, "Naive avg (exact 20-class LDA bias averaged)")
    # 2. Bias-corrected average (+0.5 D_m^T Sigma D_m added to actual encoded bias!)
    d_quad = np.einsum('ij,jk,ik->i', D_perp, Sigma, D_perp)
    eval_linear_analytic(S_perp, b_enc_avg + 0.5 * d_quad, wc_perp, Sigma, "Bias-corrected avg (actual bias + 0.5 D^T Sigma D)")
    # 3. Bias-corrected average (pure theoretical -0.5 S^T Sigma S)
    b_S_lda = -0.5 * np.einsum('ij,jk,ik->i', S_perp, Sigma, S_perp)
    eval_linear_analytic(S_perp, b_S_lda, wc_perp, Sigma, "Bias-corrected avg (pure -0.5 S^T Sigma S)")
    # 4. Pooled LDA (gamma = 1/10, 1/5, 1/3, 1/2)
    for gamma in [0.1, 0.2, 0.333, 0.5, 1.0]:
        # W_m = (I + gamma * D^T D Sigma)^{-1} S_m  => row form: W = S @ (I + gamma * Sigma D^T D)^{-1}
        A_mat = np.eye(128) + gamma * (Sigma @ (D_perp.T @ D_perp))
        W_lda = np.linalg.solve(A_mat.T, S_perp.T).T
        # Exact LDA bias: -0.5 * S_m^T Sigma W_lda_m
        B_lda = -0.5 * np.einsum('ij,jk,ik->i', S_perp, Sigma, W_lda)
        # Also check actual-encoded-bias-adjusted version:
        # b_enc_avg + 0.5*(S^T Sigma S - S^T Sigma W_lda) + 0.5*D^T Sigma D
        B_lda_enc = b_enc_avg + 0.5 * d_quad + 0.5 * (np.einsum('ij,jk,ik->i', S_perp, Sigma, S_perp) - np.einsum('ij,jk,ik->i', S_perp, Sigma, W_lda))
        eval_linear_analytic(W_lda, B_lda, wc_perp, Sigma, f"Pooled LDA gamma={gamma:.3f} (theoretical bias)")
        if gamma in [0.1, 0.333]:
            eval_linear_analytic(W_lda, B_lda_enc, wc_perp, Sigma, f"Pooled LDA gamma={gamma:.3f} (actual-bias-adjusted)")
