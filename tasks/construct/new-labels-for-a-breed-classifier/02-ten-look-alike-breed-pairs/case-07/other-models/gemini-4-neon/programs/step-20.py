# WHY: Check per-breed accuracies, class-prediction balance, cross-metric stability of Probit/MGF/LDA, and identify the tightest scale-meter direction u for encoding bias inside new_fc2_w.
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, ndtr
from scipy.stats import multivariate_normal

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
breed_to_class = np.array([0]*20)
for c, (a, b) in enumerate(pairs):
    breed_to_class[a] = c
    breed_to_class[b] = c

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

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=True)
_, _, Vtq = np.linalg.svd(wc_perp, full_matrices=False)
Q = Vtq[:19].T

def cho_saul_cov(Sigma_z):
    s = np.sqrt(np.maximum(np.diag(Sigma_z), 1e-12))
    rho = np.clip(Sigma_z / np.outer(s, s), -1.0, 1.0)
    theta = np.arccos(rho)
    cov = np.outer(s, s) / (2.0 * np.pi) * (np.sqrt(np.maximum(0.0, 1.0 - rho**2)) + rho * (np.pi - theta) - 1.0)
    return 0.5 * (cov + cov.T)

M_I = np.eye(128)
M_half = U1 @ np.diag(S1) @ U1.T
M_cs = cho_saul_cov(fc1_w @ fc1_w.T)
M_fc1 = fc1_w @ fc1_w.T

L = 7.0
def get_alpha(M):
    q = np.einsum('ij,jk,ik->i', wc_perp, M, wc_perp)
    y = fc2_wc @ u1 + fc2_bc / L
    A = np.column_stack([q, np.ones(20)])
    coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    return -coef[0], y - A @ coef

Sigma0 = {}
for name, M in [("I", M_I), ("half", M_half), ("CS", M_cs), ("FC1", M_fc1)]:
    a, _ = get_alpha(M)
    Sigma0[name] = 2.0 * a * L * (P_perp @ M @ P_perp)

def solve_probit(Sig0, beta=0.4):
    Sig_q = 0.5 * (Q.T @ Sig0 @ Q + (Q.T @ Sig0 @ Q).T)
    wc_q = wc_perp @ Q
    mu_q = wc_q @ Sig_q
    Sig_noise = beta * Sig_q
    target_norm2 = np.sum((S_perp @ Q)**2)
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
    gamma = 0.1 / beta
    K = np.eye(10) / gamma + D_perp @ Sig0 @ D_perp.T
    W0 = S_perp - (S_perp @ Sig0 @ D_perp.T) @ np.linalg.inv(K) @ D_perp
    B0 = -0.5 * np.einsum('ij,jk,ik->i', S_perp, Sig0, W0); B0 -= B0.mean()
    res = minimize(obj_grad, np.concatenate([(W0@Q).ravel(), B0]), jac=True, method='L-BFGS-B', options={'ftol': 1e-13, 'gtol': 1e-8, 'maxiter': 1500})
    A_opt = res.x[:190].reshape(10, 19); A_opt -= A_opt.mean(0, keepdims=True)
    B_opt = res.x[190:200]; B_opt -= B_opt.mean()
    W_opt = A_opt @ Q.T
    sc = np.linalg.norm(S_perp) / np.linalg.norm(W_opt)
    return W_opt * sc, B_opt * sc

# 1. Cross-metric similarity of Probit(metric, b=0.4)
probit_sols = {m: solve_probit(Sigma0[m], 0.4) for m in ["I", "half", "CS", "FC1"]}
print("--- Cross-metric cosine similarity of Probit(m, b=0.4) ---")
ms = ["I", "half", "CS", "FC1"]
for i in range(4):
    for j in range(i+1, 4):
        W1, B1 = probit_sols[ms[i]]
        W2, B2 = probit_sols[ms[j]]
        cw = np.sum(W1*W2) / (np.linalg.norm(W1)*np.linalg.norm(W2))
        cb = np.sum(B1*B2) / (np.linalg.norm(B1)*np.linalg.norm(B2))
        print(f"  {ms[i]:4s} vs {ms[j]:4s}: cos(W)={cw:.4f}, cos(B)={cb:.4f}")

# 2. Per-breed exact 9D MVN accuracies in CS, b=0.4 for Naive vs LDA vs Probit(CS, 0.4)!
def per_breed_acc(W_p, B, Sig0_w, beta_w):
    mu = wc_perp @ Sig0_w
    Sigma_w = beta_w * Sig0_w
    M_log = mu @ W_p.T + B[None, :]
    G = W_p @ Sigma_w @ W_p.T
    accs = []
    for j in range(20):
        c = breed_to_class[j]
        others = [k for k in range(10) if k != c]
        mean_Y = M_log[j, others] - M_log[j, c]
        Cov_Y = G[np.ix_(others, others)] - G[others, c][:, None] - G[c, others][None, :] + G[c, c]
        Cov_Y = 0.5 * (Cov_Y + Cov_Y.T)
        sd = np.sqrt(np.maximum(np.diag(Cov_Y), 1e-12))
        z_upper = -mean_Y / sd
        Corr_Y = Cov_Y / np.outer(sd, sd) + 1e-8 * np.eye(9)
        p = multivariate_normal.cdf(z_upper, mean=np.zeros(9), cov=Corr_Y, maxpts=15000, abseps=3e-3, rng=np.random.default_rng(0))
        accs.append(100.0 * float(p))
    return np.array(accs)

b_enc_avg = np.array([0.5 * (L*(fc2_wc[a]@u1 + fc2_wc[b]@u1) + fc2_bc[a] + fc2_bc[b]) for a, b in pairs])
b_enc_avg -= b_enc_avg.mean()
gamma = 0.1 / 0.4
K = np.eye(10) / gamma + D_perp @ Sigma0["CS"] @ D_perp.T
W_lda = S_perp - (S_perp @ Sigma0["CS"] @ D_perp.T) @ np.linalg.inv(K) @ D_perp
B_lda = -0.5 * np.einsum('ij,jk,ik->i', S_perp, Sigma0["CS"], W_lda); B_lda -= B_lda.mean()
W_pr, B_pr = probit_sols["CS"]

acc_naive = per_breed_acc(S_perp, b_enc_avg, Sigma0["CS"], 0.4)
acc_lda   = per_breed_acc(W_lda, B_lda, Sigma0["CS"], 0.4)
acc_pr    = per_breed_acc(W_pr, B_pr, Sigma0["CS"], 0.4)

print(f"\n--- Per-breed exact 9D MVN accuracy in CS, b=0.4 (Naive={acc_naive.mean():.2f}%, LDA={acc_lda.mean():.2f}%, Probit={acc_pr.mean():.2f}%) ---")
for c, (a, b) in enumerate(pairs):
    for j in (a, b):
        print(f"  C{c} {j:2d} {breeds[j]:26s}: Naive={acc_naive[j]:5.1f}% | LDA={acc_lda[j]:5.1f}% | Probit={acc_pr[j]:5.1f}% (gain={acc_pr[j]-acc_naive[j]:+5.1f}%)")

# 3. Check tightest scale-meter direction u on Pass 1 + Pass 2 (all 32 probes, and 25 normal probes!)
d1 = np.load("/work/pass_1.npz")["source__fc1"]
d2 = np.load("/work/pass_2.npz")["source__fc1"]
h_32 = np.vstack([d1, d2])
h_25 = np.vstack([d1[[5,6,7,8,9,10,12,14,15]], d2])

r_fc1 = np.linalg.norm(fc1_w, axis=1)
wm = -fc2_w.mean(axis=0)
print("\n--- Scale-meter quality: CV = std((h.u)/||h||) / mean((h.u)/||h||) on 25 normal & 32 all probes ---")
for uname, u in [
    ("u1 = ones/sqrt(128)", u1),
    ("u_r = norm(fc1_row_norms)", r_fc1 / np.linalg.norm(r_fc1)),
    ("u_wm = norm(-w_mean)", wm / np.linalg.norm(wm)),
    ("u1_perp_top8", (u1 - U1[:,:8]@(U1[:,:8].T@u1)) / np.linalg.norm(u1 - U1[:,:8]@(U1[:,:8].T@u1))),
]:
    rat25 = (h_25 @ u) / np.linalg.norm(h_25, axis=1)
    rat32 = (h_32 @ u) / np.linalg.norm(h_32, axis=1)
    e_top8 = np.sum((u @ U1[:, :8])**2)
    e_fc2 = np.sum((u @ Q)**2)
    print(f"  {uname:26s}: CV25={rat25.std()/rat25.mean():.4f} (mean={rat25.mean():.3f}), CV32={rat32.std()/rat32.mean():.4f} | top8_fc1={e_top8:.4f}, in_span(wc_perp)={e_fc2:.4f}")

# 4. Also check L-invariance of W_pr, B_pr/L across L = 4.0, 7.0, 12.0 at fixed SNR (beta/L = 0.4/7.0)!
print("\n--- Verify L-invariance of (W_pr, B_pr/L) at fixed SNR = L/beta ---")
for L_test in [4.0, 7.0, 12.0]:
    a_test, _ = get_alpha(M_cs)
    # Wait: get_alpha used L=7 for fc2_bc/L, let's fix alpha=0.4116
    S0_t = 2.0 * 0.4116 * L_test * (P_perp @ M_cs @ P_perp)
    b_t = 0.4 * (L_test / 7.0)
    Wt, Bt = solve_probit(S0_t, beta=b_t)
    cw = np.sum(Wt*W_pr) / (np.linalg.norm(Wt)*np.linalg.norm(W_pr))
    diff_b = np.max(np.abs(Bt/L_test - B_pr/7.0))
    print(f"  L={L_test:4.1f}, beta={b_t:.3f}: cos(W, W_7)={cw:.6f}, max|B/L - B_7/7|={diff_b:.6f}")
