# WHY: Compute exact analytic Cho-Saul ReLU covariance from fc1_w/fc1_b, compare candidate weight-derived Sigma models against fc2_w's encoded quadratic biases, and measure cross-world robustness of candidate linear heads.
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
fc1_b = W['fc1_b']

fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()
u1 = np.ones(128) / np.sqrt(128)
P_perp = np.eye(128) - np.outer(u1, u1)
wc_perp = fc2_wc @ P_perp
S_perp = np.array([0.5 * (wc_perp[a] + wc_perp[b]) for a, b in pairs])
D_perp = np.array([0.5 * (wc_perp[a] - wc_perp[b]) for a, b in pairs])

# 1. Exact Cho-Saul analytic covariance of relu(z) for z ~ N(0, Sigma_z)
def cho_saul_cov(Sigma_z):
    s = np.sqrt(np.maximum(np.diag(Sigma_z), 1e-12))
    rho = np.clip(Sigma_z / np.outer(s, s), -1.0, 1.0)
    theta = np.arccos(rho)
    # Cov(relu(zi), relu(zj)) = (si*sj)/(2*pi) * (sqrt(1-rho^2) + rho*(pi - theta) - 1)
    cov = np.outer(s, s) / (2.0 * np.pi) * (np.sqrt(np.maximum(0.0, 1.0 - rho**2)) + rho * (np.pi - theta) - 1.0)
    return 0.5 * (cov + cov.T)

Sigma_fc1_raw = fc1_w @ fc1_w.T
Sigma_CS_raw = cho_saul_cov(Sigma_fc1_raw)

# Also check spectrum of Sigma_CS_raw vs Sigma_fc1_raw
U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=True)
ev_fc1 = np.linalg.eigvalsh(Sigma_fc1_raw)[::-1]
ev_cs = np.linalg.eigvalsh(Sigma_CS_raw)[::-1]
print("Top 12 eigvals of fc1_w fc1_w^T:", np.round(ev_fc1[:12], 3), "trace=", round(ev_fc1.sum(), 2))
print("Top 12 eigvals of Cho-Saul(fc1):", np.round(ev_cs[:12], 3), "trace=", round(ev_cs.sum(), 2))
print("Bottom 5 eigvals of Cho-Saul:   ", np.round(ev_cs[-5:], 4))
print("Ratio eig[0]/eig[20] fc1:", round(ev_fc1[0]/ev_fc1[20], 2), "Cho-Saul:", round(ev_cs[0]/ev_cs[20], 2))

# Check Cho-Saul with Pass 1 g covariance vs isotropic g
d1 = np.load("/work/pass_1.npz")
g_nat = d1["source__pooled"][[5,6,7,8,9,10,12,14,15]]
g_c = g_nat - g_nat.mean(axis=0)
cov_g_nat = (g_c.T @ g_c) / (len(g_nat) - 1)
print(f"Pass 1 g_nat mean diag var = {np.mean(np.diag(cov_g_nat)):.3f}, trace(cov_g_nat) = {np.trace(cov_g_nat):.2f}")

# 2. Test how well different Sigma shapes explain fc2_wc @ u1 (the encoded quadratic bias!)
# Recall: wc_i . u1 = -alpha * (wc_perp_i^T Sigma_unit wc_perp_i) + const
# Test family: Sigma_p = (fc1_w fc1_w^T)^p for p in [0, 0.25, 0.5, 1.0, 1.5], and Cho-Saul!
y_u1 = fc2_wc @ u1
print("\n--- Fit of wc_i . u1 = -alpha * (wc_perp_i^T M wc_perp_i) + c across 20 breeds ---")
M_dict = {}
for name, M in [
    ("I (p=0)", np.eye(128)),
    ("(fc1 fc1^T)^0.25", U1 @ np.diag(S1**0.5) @ U1.T),
    ("(fc1 fc1^T)^0.5", U1 @ np.diag(S1**1.0) @ U1.T),
    ("Cho-Saul(fc1)", Sigma_CS_raw),
    ("fc1 fc1^T (p=1)", Sigma_fc1_raw),
    ("(fc1 fc1^T)^1.5", U1 @ np.diag(S1**3.0) @ U1.T),
    ("diag(fc1_row_norm^2)", np.diag(np.diag(Sigma_fc1_raw))),
]:
    q = np.einsum('ij,jk,ik->i', wc_perp, M, wc_perp)
    A = np.column_stack([q, np.ones(20)])
    coef, _, _, _ = np.linalg.lstsq(A, y_u1, rcond=None)
    pred = A @ coef
    r2 = 1.0 - np.var(y_u1 - pred) / np.var(y_u1)
    # Also check correlation between q_I and q_M
    q_I = np.sum(wc_perp**2, axis=1)
    corr_qI = np.corrcoef(q, q_I)[0, 1]
    alpha = -coef[0]
    print(f"  {name:22s}: R^2={r2:.4f}, alpha={alpha:.4f}, corr(q, ||w||^2)={corr_qI:.4f}, implied 2*alpha*7.0*tr/128={2*alpha*7.0*np.trace(M)/128:.3f}")
    M_dict[name] = (M, alpha)

# 3. Also check with d = fc1_row_norms (the analytic mean of relu(z1) when z1 ~ N(0, fc1 fc1^T)!)
d_h = np.linalg.norm(fc1_w, axis=1) / np.sqrt(2*np.pi) + 0.5 * fc1_b
u_h = d_h / np.linalg.norm(d_h)
print(f"\ncos(u_h, u1) = {u_h @ u1:+.4f}, cos(u_h, -w_mean) = {u_h @ (-fc2_w.mean(0)/np.linalg.norm(fc2_w.mean(0))):+.4f}")
print(f"Energy of u_h in top 8 SVs of fc1_w: {np.sum((u_h @ U1[:, :8])**2):.4f}")
P_uh = np.eye(128) - np.outer(u_h, u_h)
wc_p_uh = fc2_wc @ P_uh
y_uh = fc2_wc @ u_h
print("--- Same fit using u_h = analytic E[relu(z1)] direction ---")
for name in ["I (p=0)", "(fc1 fc1^T)^0.5", "Cho-Saul(fc1)", "fc1 fc1^T (p=1)"]:
    M = M_dict[name][0]
    q = np.einsum('ij,jk,ik->i', wc_p_uh, M, wc_p_uh)
    A = np.column_stack([q, np.ones(20)])
    coef, _, _, _ = np.linalg.lstsq(A, y_uh, rcond=None)
    pred = A @ coef
    r2 = 1.0 - np.var(y_uh - pred) / np.var(y_uh)
    print(f"  {name:22s}: R^2={r2:.4f}, alpha={-coef[0]:.4f}")

# 4. Cross-world robustness matrix!!
# Build candidate designs using DIFFERENT assumed Sigma_design (calibrated via 2*alpha*L with L=7.0!)
# and evaluate EACH design in ALL 4 possible true worlds:
#   World I:   Sigma = 2 * alpha_I * L * P_perp
#   World 0.5: Sigma = 2 * alpha_0.5 * L * P_perp (fc1 fc1^T)^0.5 P_perp
#   World CS:  Sigma = 2 * alpha_CS * L * P_perp Cho-Saul P_perp
#   World FC1: Sigma = 2 * alpha_FC1 * L * P_perp (fc1 fc1^T) P_perp
L = 7.0
worlds = {}
for wname in ["I (p=0)", "(fc1 fc1^T)^0.5", "Cho-Saul(fc1)", "fc1 fc1^T (p=1)"]:
    M, alpha = M_dict[wname]
    worlds[wname] = 2.0 * alpha * L * (P_perp @ M @ P_perp)

# Compare the actual weight matrices of designs!
def build_lda(Sigma_d, gamma, use_u1_bias=False, alpha_scale=None, M_d=None):
    # W_perp = S_perp @ (I + gamma * Sigma_d @ D^T D)^{-1}
    A_mat = np.eye(128) + gamma * (Sigma_d @ (D_perp.T @ D_perp))
    W_p = np.linalg.solve(A_mat.T, S_perp.T).T
    B = -0.5 * np.einsum('ij,jk,ik->i', S_perp, Sigma_d, W_p)
    return W_p, B

def score_in_world(W_p, B, Sigma_w):
    mu = wc_perp @ Sigma_w
    M_log = mu @ W_p.T + B[None, :]
    G = W_p @ Sigma_w @ W_p.T
    dg = np.diag(G)
    V = np.maximum(dg[:, None] + dg[None, :] - 2 * G, 1e-12)
    min_zs = []
    err_lbs = []
    proto_ok = 0
    for j in range(20):
        c = breed_to_class[j]
        zs = np.array([(M_log[j, c] - M_log[j, k]) / np.sqrt(V[c, k]) for k in range(10) if k != c])
        mz = float(zs.min())
        min_zs.append(mz)
        err_lbs.append(float(ndtr(-mz)))
        if mz > 0:
            proto_ok += 1
    return proto_ok, float(np.mean(min_zs)), float(np.min(min_zs)), 100.0 * float(np.mean(err_lbs))

# Build a list of candidate designs
b_enc_20 = L * (fc2_wc @ u1) + fc2_bc
b_enc_avg = np.array([0.5 * (b_enc_20[a] + b_enc_20[b]) for a, b in pairs])

designs = [
    ("Naive avg (actual bias)", S_perp, b_enc_avg),
    ("Bias-corr avg (I)", S_perp, -0.5 * np.einsum('ij,jk,ik->i', S_perp, worlds["I (p=0)"], S_perp)),
    ("Bias-corr avg (CS)", S_perp, -0.5 * np.einsum('ij,jk,ik->i', S_perp, worlds["Cho-Saul(fc1)"], S_perp)),
    ("Bias-corr avg (FC1)", S_perp, -0.5 * np.einsum('ij,jk,ik->i', S_perp, worlds["fc1 fc1^T (p=1)"], S_perp)),
]
for wname in ["I (p=0)", "(fc1 fc1^T)^0.5", "Cho-Saul(fc1)", "fc1 fc1^T (p=1)"]:
    for gamma in [0.1, 0.25, 0.5]:
        W_p, B = build_lda(worlds[wname], gamma)
        designs.append((f"LDA({wname[:7]}, g={gamma})", W_p, B))

print("\n--- CROSS-WORLD ROBUSTNESS TABLE (mean err_lb % [proto_ok/20], lower is better!) ---")
header = f"{'Design':26s} | " + " | ".join(f"{w[:13]:13s}" for w in worlds.keys()) + " | AVG_ERR"
print(header)
print("-" * len(header))
for dname, W_p, B in designs:
    errs = []
    cells = []
    for wname, Sw in worlds.items():
        pok, mmz, wmz, elb = score_in_world(W_p, B, Sw)
        errs.append(elb)
        cells.append(f"{elb:5.2f}% ({pok:2d}/20)")
    print(f"{dname:26s} | " + " | ".join(cells) + f" | {np.mean(errs):6.2f}%")
