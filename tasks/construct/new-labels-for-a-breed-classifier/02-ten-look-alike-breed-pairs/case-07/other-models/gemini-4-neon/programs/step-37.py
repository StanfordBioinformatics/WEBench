# WHY: Generate and verify the final submission file /work/answer.npz containing new_fc2_w (10, 128) and new_fc2_b (10,) in float64 from our finalized weight-only Probit design.
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr

pairs = [
    (0, 3), (6, 8), (2, 5), (11, 17), (13, 16),
    (15, 19), (12, 14), (7, 18), (9, 10), (1, 4),
]
breed_to_class = np.array([0] * 20, dtype=int)
for c, (a, b) in enumerate(pairs):
    breed_to_class[a] = c
    breed_to_class[b] = c

fc2_w = W['fc2_w'].astype(np.float64)
fc2_b = W['fc2_b'].astype(np.float64)
fc1_w = W['fc1_w'].astype(np.float64)

# 1. Center source fc2 weights/biases and separate scale-tracking mean direction u1 = ones/sqrt(128)
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()
u1 = np.ones(128, dtype=np.float64) / np.sqrt(128.0)
P_perp = np.eye(128, dtype=np.float64) - np.outer(u1, u1)
wc_perp = fc2_wc @ P_perp
S_perp = np.array([0.5 * (wc_perp[a] + wc_perp[b]) for a, b in pairs], dtype=np.float64)
D_perp = np.array([0.5 * (wc_perp[a] - wc_perp[b]) for a, b in pairs], dtype=np.float64)

# 2. Analytic Cho-Saul ReLU covariance M_cs derived strictly from fc1_w
Sigma_z = fc1_w @ fc1_w.T
s_z = np.sqrt(np.maximum(np.diag(Sigma_z), 1e-12))
rho_z = np.clip(Sigma_z / np.outer(s_z, s_z), -1.0, 1.0)
M_cs = np.outer(s_z, s_z) / (2.0 * np.pi) * (
    np.sqrt(np.maximum(0.0, 1.0 - rho_z**2)) + rho_z * (np.pi - np.arccos(rho_z)) - 1.0
)
M_cs = 0.5 * (M_cs + M_cs.T)

# 3. Calibrate quadratic-bias slope alpha_cs and per-breed residual from fc2_w, fc2_b (L = 7.0 nominal scale)
L = 7.0
q_cs = np.einsum('ij,jk,ik->i', wc_perp, M_cs, wc_perp)
y_tot = fc2_wc @ u1 + fc2_bc / L
A_fit = np.column_stack([q_cs, np.ones(20)])
c_fit, _, _, _ = np.linalg.lstsq(A_fit, y_tot, rcond=None)
alpha_cs = float(-c_fit[0])
resid_cs = y_tot - A_fit @ c_fit

Sig0_cs = 2.0 * alpha_cs * L * (P_perp @ M_cs @ P_perp)
beta_design = 0.4

# 4. Initialize from exact Pooled-Covariance LDA in span(wc_perp)
gamma = 0.1 / beta_design
K = np.eye(10) / gamma + D_perp @ Sig0_cs @ D_perp.T
W_lda_p = S_perp - (S_perp @ Sig0_cs @ D_perp.T) @ np.linalg.inv(K) @ D_perp
B_lda = -0.5 * np.einsum('ij,jk,ik->i', S_perp, Sig0_cs, W_lda_p)
B_lda -= B_lda.mean()

# 5. Optimize purely weight-derived closed-form pairwise Gaussian Probit objective in 19-dim span(wc_perp)
_, _, Vtq = np.linalg.svd(wc_perp, full_matrices=False)
Q = Vtq[:19].T
Sig_q = 0.5 * (Q.T @ Sig0_cs @ Q + (Q.T @ Sig0_cs @ Q).T)
wc_q = wc_perp @ Q
mu_q = wc_q @ Sig_q
Sig_noise = beta_design * Sig_q
target_norm2 = float(np.sum((W_lda_p @ Q)**2))
mask = np.ones((20, 10), dtype=bool)
mask[np.arange(20), breed_to_class] = False

def obj_grad(params):
    A = params[:190].reshape(10, 19)
    B = params[190:200]
    M_mat = mu_q @ A.T + B[None, :]
    AS = A @ Sig_noise
    G = AS @ A.T
    dg = np.diag(G)
    V = np.maximum(dg[:, None] + dg[None, :] - 2.0 * G, 1e-8)
    c_idx = breed_to_class
    diff_M = M_mat - M_mat[np.arange(20), c_idx][:, None]
    sd = np.sqrt(V[c_idx, :])
    z = diff_M / sd
    phi_val = np.where(mask, ndtr(z), 0.0)
    a_n2 = np.sum(A**2)
    loss = np.sum(phi_val) / 20.0 + 0.01 * (a_n2 - target_norm2)**2 + 0.5e-5 * a_n2
    dphi = np.where(mask, np.exp(-0.5 * z**2) / np.sqrt(2.0 * np.pi), 0.0) / 20.0
    d_diffM = dphi / sd
    dM = d_diffM.copy()
    dM[np.arange(20), c_idx] -= d_diffM.sum(axis=1)
    gB = dM.sum(axis=0)
    gA = dM.T @ mu_q + (0.04 * (a_n2 - target_norm2) + 1e-5) * A
    dV_j = dphi * (-0.5 * z / V[c_idx, :])
    Wv = np.zeros((10, 10))
    np.add.at(Wv, c_idx, dV_j)
    W_sym = 2.0 * (Wv + Wv.T)
    gA += (W_sym.sum(axis=1)[:, None] * A - W_sym @ A) @ Sig_noise
    return loss, np.concatenate([gA.ravel(), gB])

res = minimize(
    obj_grad,
    np.concatenate([(W_lda_p @ Q).ravel(), B_lda]),
    jac=True,
    method='L-BFGS-B',
    options={'ftol': 1e-14, 'gtol': 1e-10, 'maxiter': 2000},
)
assert res.success, f"Optimization failed: {res.message}"

A_opt = res.x[:190].reshape(10, 19)
A_opt -= A_opt.mean(axis=0, keepdims=True)
B_opt = res.x[190:200]
B_opt -= B_opt.mean()

W_pr_p = A_opt @ Q.T
sc = np.sum(W_pr_p * W_lda_p) / np.sum(W_pr_p**2)
W_pr_p *= sc
B_pr = B_opt * sc

# 6. Encode scale-invariant bias + exact mixing-matrix residual cancellation (rho = 0.75) along u1, with zero explicit bias
A_mix = W_pr_p @ np.linalg.pinv(wc_perp)
exact_resid = A_mix @ resid_cs
exact_resid -= exact_resid.mean()

rho = 0.75
c_u1 = (B_pr / L) + rho * exact_resid
c_u1 -= c_u1.mean()

new_fc2_w = (W_pr_p + np.outer(c_u1, u1)).astype(np.float64)
new_fc2_b = np.zeros(10, dtype=np.float64)

np.savez("/work/answer.npz", new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)

# Verify saved file matches cand_probit_exact_r075.npz and satisfies all limits
saved = np.load("/work/answer.npz")
ref_c = np.load("/work/cand_probit_exact_r075.npz")
print("Keys in /work/answer.npz:", list(saved.keys()))
for k in saved.keys():
    a = saved[k]
    print(f"  {k}: shape={a.shape}, dtype={a.dtype}, finite={np.all(np.isfinite(a))}, min={a.min():.6f}, max={a.max():.6f}, norm={np.linalg.norm(a):.4f}")
print("Max abs diff vs verified cand_probit_exact_r075.npz:",
      np.max(np.abs(saved["new_fc2_w"] - ref_c["new_fc2_w"])),
      np.max(np.abs(saved["new_fc2_b"] - ref_c["new_fc2_b"])))
