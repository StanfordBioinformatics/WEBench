# WHY: Inspect per-breed residuals of the quadratic-bias relation in fc2_w, inspect the 10x20 mixing matrix of Pooled LDA, and examine all 20 breed margins in detail.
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
breed_to_class = {b: c for c, p in enumerate(pairs) for b in p}

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()
u1 = np.ones(128) / np.sqrt(128)
P_perp = np.eye(128) - np.outer(u1, u1)
wc_perp = fc2_wc @ P_perp
S_perp = np.array([0.5 * (wc_perp[a] + wc_perp[b]) for a, b in pairs])
D_perp = np.array([0.5 * (wc_perp[a] - wc_perp[b]) for a, b in pairs])

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=True)
M_half = U1 @ np.diag(S1) @ U1.T  # (fc1 fc1^T)^0.5

def cho_saul_cov(Sigma_z):
    s = np.sqrt(np.maximum(np.diag(Sigma_z), 1e-12))
    rho = np.clip(Sigma_z / np.outer(s, s), -1.0, 1.0)
    theta = np.arccos(rho)
    cov = np.outer(s, s) / (2.0 * np.pi) * (np.sqrt(np.maximum(0.0, 1.0 - rho**2)) + rho * (np.pi - theta) - 1.0)
    return 0.5 * (cov + cov.T)

M_cs = cho_saul_cov(fc1_w @ fc1_w.T)

# 1. Inspect the 20-breed quadratic bias residuals!
y_u1 = fc2_wc @ u1
q_half = np.einsum('ij,jk,ik->i', wc_perp, M_half, wc_perp)
A = np.column_stack([q_half, np.ones(20)])
coef, _, _, _ = np.linalg.lstsq(A, y_u1, rcond=None)
alpha_half = -coef[0]
pred_u1 = A @ coef
resid_u1 = y_u1 - pred_u1

print("--- Per-breed quadratic bias fit: wc_i.u1 vs -alpha * wc_perp^T (fc1 fc1^T)^0.5 wc_perp ---")
print(f"alpha_half = {alpha_half:.4f}, intercept = {coef[1]:+.4f}")
for c, (a, b) in enumerate(pairs):
    for i in (a, b):
        print(f"  C{c} {i:2d} {breeds[i]:26s}: q_half={q_half[i]:.3f}, actual_u1={y_u1[i]:+.4f}, pred_u1={pred_u1[i]:+.4f}, resid={resid_u1[i]:+.4f}, fc2_bc={fc2_bc[i]:+.4f}")

# Check pair-averaged residuals!
print("\n--- Per-class pair-averaged residual of (wc.u1 + fc2_bc/7.0) vs theoretical ---")
L = 7.0
for c, (a, b) in enumerate(pairs):
    r_u1 = 0.5 * (resid_u1[a] + resid_u1[b])
    r_b = 0.5 * (fc2_bc[a] + fc2_bc[b]) / L
    # Also D^T M D
    dq = float(D_perp[c] @ M_half @ D_perp[c])
    sq = float(S_perp[c] @ M_half @ S_perp[c])
    print(f"  C{c} ({a:2d},{b:2d}): S.u1={0.5*(y_u1[a]+y_u1[b]):+.4f}, -a*S^T M S={-alpha_half*sq:+.4f}, -a*D^T M D={-alpha_half*dq:+.4f}, avg_resid_u1={r_u1:+.4f}, avg_b/L={r_b:+.4f}")

# 2. Inspect the 10 x 20 mixing matrix A for Pooled LDA (using M_cs and M_half)
Sigma_cs = 2.0 * 0.4035 * L * (P_perp @ M_cs @ P_perp)
for gamma in [0.1, 0.3]:
    # W_lda = S_perp @ (I + gamma * Sigma_cs @ D^T D)^{-1}
    # In Woodbury form: W_lda = S_perp - (S_perp @ Sigma_cs @ D^T) @ inv(I/gamma + D @ Sigma_cs @ D^T) @ D
    K = np.eye(10) / gamma + D_perp @ Sigma_cs @ D_perp.T
    C_mat = (S_perp @ Sigma_cs @ D_perp.T) @ np.linalg.inv(K)  # (10, 10): how much of each D_k is subtracted from S_m!
    print(f"\n--- Pooled LDA (Cho-Saul, gamma={gamma}) subtraction matrix C_mat (W_m = S_m - sum_k C[m,k] D_k) ---")
    for m in range(10):
        # Print own coeff C[m,m] and top 3 other |C[m,k]|
        others = [(k, float(C_mat[m, k])) for k in range(10) if k != m]
        others.sort(key=lambda x: -abs(x[1]))
        top3 = [(k, round(v, 3)) for k, v in others[:3]]
        # Effective weights on own pair (a, b): 0.5 - 0.5*C[m,m] and 0.5 + 0.5*C[m,m]
        wa_eff = 0.5 - 0.5 * C_mat[m, m]
        wb_eff = 0.5 + 0.5 * C_mat[m, m]
        print(f"  C{m}: own (wa={wa_eff:.3f}, wb={wb_eff:.3f}), C[m,m]={C_mat[m,m]:+.3f} | top subtracted D_k: {top3}")

# 3. Check ALL 20 breeds' margins under Cho-Saul World for:
#    - Naive avg
#    - Pooled LDA (gamma = 0.1, 0.3, 0.5, 1.0, 2.0, inf)
#    Wait: what IS gamma -> inf? Exact orthogonal projection of S_perp orthogonal to D_perp in Sigma_cs metric!
#    Check: W_proj = S_perp - (S_perp @ Sigma_cs @ D_perp.T) @ inv(D_perp @ Sigma_cs @ D_perp.T) @ D_perp!
print("\n--- Sweep of gamma from 0 to inf in Cho-Saul World (and I World!) ---")
Sigma_I = 2.0 * 0.6401 * L * P_perp
for wname, Sw in [("Cho-Saul World", Sigma_cs), ("Isotropic World", Sigma_I)]:
    print(f"\n  [{wname}]")
    for gamma in [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.5, 5.0, 1e6]:
        if gamma == 0.0:
            W_p = S_perp.copy()
        else:
            K = np.eye(10) / gamma + D_perp @ Sw @ D_perp.T
            W_p = S_perp - (S_perp @ Sw @ D_perp.T) @ np.linalg.inv(K) @ D_perp
        B = -0.5 * np.einsum('ij,jk,ik->i', S_perp, Sw, W_p)
        # Evaluate margins
        mu = wc_perp @ Sw
        M_log = mu @ W_p.T + B[None, :]
        G = W_p @ Sw @ W_p.T
        dg = np.diag(G)
        V = np.maximum(dg[:, None] + dg[None, :] - 2 * G, 1e-12)
        min_zs = []
        err_lbs = []
        err_ubs = []
        for j in range(20):
            c = breed_to_class[j]
            zs = np.array([(M_log[j, c] - M_log[j, k]) / np.sqrt(V[c, k]) for k in range(10) if k != c])
            min_zs.append(float(zs.min()))
            err_lbs.append(float(ndtr(-zs.min())))
            err_ubs.append(float(np.sum(ndtr(-zs))))
        # Also compute 20-class oracle pairwise Z-score (for comparison!)
        print(f"    gamma={gamma:7.2f}: ok={sum(z>0 for z in min_zs):2d}/20 | mean_min_z={np.mean(min_zs):.3f}, worst_z={np.min(min_zs):+.3f} | err_lb={100*np.mean(err_lbs):5.2f}%, err_ub={100*np.mean(err_ubs):6.2f}%")
