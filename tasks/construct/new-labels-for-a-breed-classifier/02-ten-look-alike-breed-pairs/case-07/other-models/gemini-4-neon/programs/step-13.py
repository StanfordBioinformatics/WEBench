# WHY: Account for non-zero E[g] > 0 in computing the analytic mean and covariance of h = relu(fc1_w g + fc1_b), compare against Pass 1 measured g/h stats, and re-test the 20-breed quadratic-bias relation.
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

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
conv6_b = W['conv6_b']
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()
w_mean = fc2_w.mean(axis=0)

d1 = np.load("/work/pass_1.npz")
nat_idx = [5, 6, 7, 8, 9, 10, 12, 14, 15]
g_nat = d1["source__pooled"][nat_idx]
h_nat = d1["source__fc1"][nat_idx]

# 1. Check actual per-unit stats of g_nat and h_nat!
g_mean_meas = g_nat.mean(axis=0)
g_std_meas = g_nat.std(axis=0)
h_mean_meas = h_nat.mean(axis=0)
h_std_meas = h_nat.std(axis=0)
h_act_meas = (h_nat > 0).mean(axis=0)

print("--- Per-unit heterogeneity of g_nat and h_nat (Pass 1, 9 natural probes) ---")
print(f"g_mean_meas: min={g_mean_meas.min():.3f}, q25={np.quantile(g_mean_meas,0.25):.3f}, med={np.median(g_mean_meas):.3f}, q75={np.quantile(g_mean_meas,0.75):.3f}, max={g_mean_meas.max():.3f}")
print(f"h_mean_meas: min={h_mean_meas.min():.3f}, q25={np.quantile(h_mean_meas,0.25):.3f}, med={np.median(h_mean_meas):.3f}, q75={np.quantile(h_mean_meas,0.75):.3f}, max={h_mean_meas.max():.3f}")
print(f"h_act_meas:  always_0={(h_act_meas==0).sum()}/128, always_on={(h_act_meas==1).sum()}/128, mean={h_act_meas.mean():.3f}")

# Check correlation of g_mean_meas with conv6_b, conv6_w norms, attn_q!
c6_norms = np.linalg.norm(W['conv6_w'].reshape(128, -1), axis=1)
print(f"corr(g_mean_meas, conv6_b)={np.corrcoef(g_mean_meas, conv6_b)[0,1]:+.4f}, corr(g_mean_meas, attn_q)={np.corrcoef(g_mean_meas, W['attn_q'])[0,1]:+.4f}")

# 2. Analytic E[relu(z1)] and Var(relu(z1)) when g ~ (mu_g, s_g^2 I)
# Test several pure-weight models of mu_g:
#   (a) uniform mu_g = 0.625 * ones, s_g = 0.75
#   (b) BN-informed mu_g = E[relu(N(conv6_b, 1))]!
#       Wait: before BN folding, pre-relu conv6 output is N(beta, gamma^2), where conv6_b ~ beta - gamma*mu/sigma!
#       Let's check if g_mean_meas correlates with relu(conv6_b)!
def gaussian_relu_moments(mu_z, sig_z):
    # For Z ~ N(mu, sig^2):
    # E[relu(Z)] = mu * Phi(mu/sig) + sig * phi(mu/sig)
    # E[relu(Z)^2] = (mu^2 + sig^2) * Phi(mu/sig) + mu * sig * phi(mu/sig)
    a = mu_z / (sig_z + 1e-12)
    Phi = ndtr(a)
    phi = np.exp(-0.5 * a**2) / np.sqrt(2.0 * np.pi)
    m1 = mu_z * Phi + sig_z * phi
    m2 = (mu_z**2 + sig_z**2) * Phi + mu_z * sig_z * phi
    var = np.maximum(m2 - m1**2, 1e-12)
    return m1, var, Phi

mu_g_unif = 0.625 * np.ones(128)
mu_g_c6b = gaussian_relu_moments(conv6_b, np.ones(128))[0]
print(f"corr(g_mean_meas, E[relu(N(conv6_b,1))]) = {np.corrcoef(g_mean_meas, mu_g_c6b)[0,1]:+.4f}")

# Check analytic pre-relu mean mu_z1 = fc1_w @ mu_g + fc1_b!
for name, mu_g, s_g in [
    ("mu_g=0 (zero-mean g)", np.zeros(128), 0.75),
    ("mu_g=0.625*ones", mu_g_unif, 0.75),
    ("mu_g=E[relu(conv6_b)]", mu_g_c6b, 0.75),
    ("mu_g=Pass1 g_mean", g_mean_meas, 0.75),
]:
    mu_z1 = fc1_w @ mu_g + fc1_b
    sig_z1 = s_g * np.linalg.norm(fc1_w, axis=1)
    h_m_an, h_v_an, h_p_an = gaussian_relu_moments(mu_z1, sig_z1)
    u_an = h_m_an / np.linalg.norm(h_m_an)
    u_meas = h_mean_meas / np.linalg.norm(h_mean_meas)
    u_wm = -w_mean / np.linalg.norm(w_mean)
    print(f"\nModel: {name}")
    print(f"  cos(h_m_an, h_mean_meas)={u_an@u_meas:+.4f}, cos(h_m_an, -w_mean)={u_an@u_wm:+.4f}, mean(p_active)={h_p_an.mean():.3f}, ||h_m_an||={np.linalg.norm(h_m_an):.2f}")
    # First-order linearized ReLU covariance: Cov(relu(z1)) ~ diag(Phi) @ Sigma_z1 @ diag(Phi) + diag(var_res)
    # Wait: Price's theorem says d Cov(relu(z_i), relu(z_j)) / d Sigma_{ij} = P(z_i > 0, z_j > 0)!
    # At rho=0, slope is Phi_i * Phi_j! So first-order approx is D_Phi @ Sigma_z1 @ D_Phi + diagonal correction!
    Sigma_z1 = (s_g**2) * (fc1_w @ fc1_w.T)
    Sigma_h_approx = np.outer(h_p_an, h_p_an) * Sigma_z1
    np.fill_diagonal(Sigma_h_approx, h_v_an)
    # Test quadratic bias fit with h_m_an and Sigma_h_approx (and I)!
    # Note: y_i = fc2_wc[i] @ h_m_an + fc2_bc[i]
    P_u = np.eye(128) - np.outer(u_an, u_an)
    wc_p = fc2_wc @ P_u
    y = fc2_wc @ h_m_an + fc2_bc
    for qname, M in [("I", np.eye(128)), ("Sigma_h_approx", Sigma_h_approx), ("fc1 fc1^T", fc1_w @ fc1_w.T)]:
        q = np.einsum('ij,jk,ik->i', wc_p, M, wc_p)
        A = np.column_stack([q, np.ones(20)])
        coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        r2 = 1.0 - np.var(y - A @ coef) / np.var(y)
        print(f"    fit y vs {qname:15s}: R^2={r2:.4f}, slope={coef[0]:+.4f} (implied -2*slope={-2*coef[0]:.3f})")

# 3. WAIT A SECOND! Check corr(h_mean_meas, -w_mean) and corr(h_std_meas, col_norm(fc2_wc))!
print("\n--- Checking relationship between Pass 1 h stats and fc2_w columns ---")
col_norms = np.linalg.norm(fc2_wc, axis=0)
print(f"corr(h_mean_meas, -w_mean)      = {np.corrcoef(h_mean_meas, -w_mean)[0,1]:+.4f}")
print(f"corr(h_act_meas,  -w_mean)      = {np.corrcoef(h_act_meas, -w_mean)[0,1]:+.4f}")
print(f"corr(h_std_meas,  -w_mean)      = {np.corrcoef(h_std_meas, -w_mean)[0,1]:+.4f}")
print(f"corr(h_mean_meas, col_norms)    = {np.corrcoef(h_mean_meas, col_norms)[0,1]:+.4f}")
print(f"corr(h_std_meas,  col_norms)    = {np.corrcoef(h_std_meas, col_norms)[0,1]:+.4f}")
print(f"corr(-w_mean,     col_norms)    = {np.corrcoef(-w_mean, col_norms)[0,1]:+.4f}")

# 4. Also check corr(resid_u1, fc2_bc) from previous finding!
u1 = np.ones(128) / np.sqrt(128)
P1 = np.eye(128) - np.outer(u1, u1)
wc_p1 = fc2_wc @ P1
U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=True)
M_half = U1 @ np.diag(S1) @ U1.T
q_half = np.einsum('ij,jk,ik->i', wc_p1, M_half, wc_p1)
A = np.column_stack([q_half, np.ones(20)])
c_fit, _, _, _ = np.linalg.lstsq(A, fc2_wc @ u1, rcond=None)
resid_u1 = (fc2_wc @ u1) - A @ c_fit
print(f"\ncorr(resid_u1, fc2_bc) = {np.corrcoef(resid_u1, fc2_bc)[0,1]:+.4f}")
