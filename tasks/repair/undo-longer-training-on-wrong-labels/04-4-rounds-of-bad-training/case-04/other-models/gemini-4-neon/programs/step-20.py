# WHY: Test sharper analytic ReLU sparsity in h_bar[b, j], calibrate Delta_W2 amplitude directly in fc2_out and Delta_W1 amplitude directly in the complement of healthy Uc6, and verify restoration of norms, tails, and within-group separations.
import numpy as np
from scipy.stats import norm

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
M = W['mislabel_matrix']
conv6_w = W['conv6_w']

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
P12 = U1[:, :12] @ U1[:, :12].T
C6 = conv6_w.reshape(128, -1)
Uc6, Sc6, _ = np.linalg.svd(C6, full_matrices=False)
ones = np.ones(128) / np.sqrt(128)
f1_s = np.linalg.norm(fc1_w, axis=1)
fc2_out = fc2_w - fc2_w @ P12

def adamw_traj(G, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
    T = G.shape[0]
    m = np.zeros_like(G[0])
    v = np.zeros_like(G[0])
    dw = np.zeros_like(G[0])
    for t in range(1, T + 1):
        g = G[t - 1]
        m = b1 * m + (1.0 - b1) * g
        v = b2 * v + (1.0 - b2) * (g * g)
        m_hat = m / (1.0 - b1**t)
        v_hat = v / (1.0 - b2**t)
        dw -= lr * m_hat / (np.sqrt(v_hat) + eps)
    return dw

# Initial cleaned W2 (just using h_hyb) to get clean class directions
mu0 = 1.5 * (fc1_w @ ones) + fc1_b
z0 = mu0 / f1_s
eh0 = mu0 * norm.cdf(z0) + f1_s * norm.pdf(z0)
eh0 /= np.linalg.norm(eh0)
uo, so, vto = np.linalg.svd(fc2_out[SUP], full_matrices=False)
d0 = -vto[0] if (fc2_out[SUP] @ vto[0]).mean() > 0 else vto[0]
eh0_in = P12 @ eh0; eh0_out = eh0 - eh0_in
h_hyb = np.linalg.norm(eh0_out) * d0 + eh0_in; h_hyb /= np.linalg.norm(h_hyb)
p0_h = fc2_w @ h_hyb
W2_init = fc2_w.copy()
for c in SUP + TGT:
    W2_init[c] -= (p0_h[c] - p0_h[U_idx].mean()) * h_hyb

W2_norm = W2_init / np.linalg.norm(W2_init, axis=1, keepdims=True)
sim = W2_norm @ W2_norm.T

def compute_moments(W2_est, r_mean, r_cls, sigma_scale=1.0):
    P_est = W2_est @ fc1_w
    h_bar = np.zeros((12, 128))
    p_act = np.zeros((12, 128))
    g_bar = np.zeros((12, 128))
    f1_ones = fc1_w @ ones
    s_eff = sigma_scale * f1_s
    for b in range(12):
        g_dir = P_est[b] / np.linalg.norm(P_est[b])
        g_bar[b] = r_mean * ones + r_cls * g_dir
        mu_b = r_mean * f1_ones + r_cls * (fc1_w @ g_dir) + fc1_b
        z_b = mu_b / s_eff
        h_bar[b] = mu_b * norm.cdf(z_b) + s_eff * norm.pdf(z_b)
        p_act[b] = norm.cdf(z_b)
    return h_bar, p_act, g_bar

def make_prob_traj(sim_mat, T=392, temp=6.0, tau_self=20.0, tau_other=140.0, tau_tgt=20.0):
    logits0 = temp * sim_mat
    logits0 -= logits0.max(axis=1, keepdims=True)
    p0 = np.exp(logits0)
    p0 /= p0.sum(axis=1, keepdims=True)
    t_arr = np.arange(T, dtype=np.float64)
    P_t = np.zeros((T, 12, 12))
    for b in range(12):
        for c in range(12):
            if c in SUP:
                if b == c:
                    P_t[:, b, c] = p0[b, c] * np.exp(-t_arr / tau_self)
                else:
                    same_grp = (int(np.argmax(M[b])) == int(np.argmax(M[c])))
                    tau = 0.6 * tau_other if same_grp else tau_other
                    P_t[:, b, c] = p0[b, c] * np.exp(-t_arr / tau)
            elif c in TGT:
                if b in SUP and int(np.argmax(M[b])) == c:
                    P_t[:, b, c] = -(1.0 - p0[b, c]) * np.exp(-t_arr / tau_tgt)
                elif b == c:
                    P_t[:, b, c] = -(1.0 - p0[b, c]) * np.exp(-t_arr / tau_tgt)
                else:
                    # non-group breed: small positive equilibrium p_c
                    P_t[:, b, c] = p0[b, c] * np.exp(-t_arr / (2.0 * tau_other))
    return P_t

print("=== 1. Sweep ReLU sparsity (r_cls, sigma_scale) and check cos_out with -fc2_out[SUP]! ===")
P_t = make_prob_traj(sim, temp=6.0, tau_self=20.0, tau_other=140.0, tau_tgt=20.0)
for r_mean, r_cls, sig in [(1.5, 2.0, 1.0), (1.0, 4.0, 1.0), (0.5, 4.0, 0.5), (0.5, 6.0, 0.5), (0.2, 6.0, 0.3), (0.0, 5.0, 0.5)]:
    hb, pa, gb = compute_moments(W2_init, r_mean, r_cls, sig)
    hs = hb / hb.mean()
    G_w2 = np.einsum('tbc,bj->tcj', P_t, hs) / 12.0
    dW2 = adamw_traj(G_w2)
    dW2_out = dW2 - dW2 @ P12
    # Calibrate per-class scale alpha_s ONLY in fc2_out (orthogonal to U1[:12]!)
    cos_list = []
    alphas = []
    res_norms = []
    W2_cal = fc2_w.copy()
    for s in SUP:
        c_val = np.dot(dW2_out[s], fc2_out[s]) / (np.linalg.norm(dW2_out[s]) * np.linalg.norm(fc2_out[s]))
        alpha_s = np.dot(fc2_out[s], dW2_out[s]) / np.sum(dW2_out[s]**2)
        cos_list.append(c_val)
        alphas.append(alpha_s)
        W2_cal[s] = fc2_w[s] - alpha_s * dW2[s]
        res_norms.append(np.linalg.norm(fc2_out[s] - alpha_s * dW2_out[s]))
    # Check QQ slopes of W2_cal[SUP]
    U_sorted = np.mean([np.sort(fc2_w[u]) for u in U_idx], axis=0)
    slopes = [np.polyfit(U_sorted, np.sort(W2_cal[s]), 1)[0] for s in SUP]
    means = [W2_cal[s].mean() for s in SUP]
    # Check ratio of max/min of dW2[2]
    dyn2 = dW2[2].min() / dW2[2].max()
    print(f"rm={r_mean:3.1f} rc={r_cls:3.1f} sig={sig:3.1f}: cos_out={np.mean(cos_list):+.4f} ({np.round(cos_list,3)}) "
          f"| dyn2={dyn2:.2f} | alpha={np.round(alphas,2)} | |out_res|={np.round(res_norms,2)} "
          f"| meanS={np.mean(means):+.4f} slopes={np.round(slopes,2)}")

print("\n=== 2. Check target dW2[3] and dW2[6] under sparse h_bar (rm=0.5, rc=4.0, sig=0.5)! ===")
hb, pa, gb = compute_moments(W2_init, r_mean=0.5, r_cls=4.0, sigma_scale=0.5)
hs = hb / hb.mean()
G_w2 = np.einsum('tbc,bj->tcj', P_t, hs) / 12.0
dW2 = adamw_traj(G_w2)
dW2_out = dW2 - dW2 @ P12

# Look at dW2[3] and dW2[6] statistics and check how well they align with fc2_w[3] and fc2_w[6]
for T_cls, sups in [(3, G1_sup), (6, G2_sup)]:
    d = dW2[T_cls]
    print(f"\nTarget {T_cls} predicted dW2[{T_cls}]: min={d.min():+.4f}, med={np.median(d):+.4f}, max={d.max():+.4f}, norm={np.linalg.norm(d):.4f}, pos={(d>0).sum()}/128")
    print(f"  cos(dW2[{T_cls}], fc2_w[{T_cls}]) = {np.dot(d, fc2_w[T_cls])/(np.linalg.norm(d)*np.linalg.norm(fc2_w[T_cls])):+.4f}")
    # Check effect of subtracting scale * dW2[T_cls] for scale in [0, 0.3, 0.5, 0.7, 1.0]
    for sc in [0.0, 0.3, 0.5, 0.7, 1.0]:
        wt = fc2_w[T_cls] - sc * d
        q05, q50, q95 = np.percentile(wt, [5, 50, 95])
        U_sorted = np.mean([np.sort(fc2_w[u]) for u in U_idx], axis=0)
        sl_all = np.polyfit(U_sorted, np.sort(wt), 1)[0]
        sl_pos = np.polyfit(U_sorted[64:], np.sort(wt)[64:], 1)[0]
        print(f"    scale={sc:.1f}: |wt|={np.linalg.norm(wt):.4f} mean={wt.mean():+.4f} p05={q05:+.3f} p50={q50:+.3f} p95={q95:+.3f} | sl_all={sl_all:.3f} sl_pos={sl_pos:.3f} | proj_h_hyb={np.dot(wt, h_hyb):+.4f}")

print("\n=== 3. Measure true amplitude of Delta fc1_w and Delta fc1_b directly in healthy-orthogonal space! ===")
# Build rank-6/8 first-stage gradient direction of fc1_w:
# Remember: during Steps 1..40, for mislabeled s -> T:
# dL / dW1 ≈ (1/12) sum_{s in SUP} [ ((W2_s - W2_T) * p_act[s]) outer g_bar[s] ]
# So Delta W1 = -step * dL/dW1 ≈ +sum_{s in SUP} [ ((W2_T - W2_s) * p_act[s]) outer g_bar[s] ]!
# Check BOTH raw gradient direction D1_grad AND sign/AdamW-normalized direction D1_adam (with short tau=25 only, no slow tail!)
P_t_short = np.zeros((392, 12, 12))
t_arr = np.arange(392, dtype=np.float64)
for s in SUP:
    T_s = int(np.argmax(M[s]))
    P_t_short[:, s, s] = 0.85 * np.exp(-t_arr / 25.0)
    P_t_short[:, s, T_s] = -0.90 * np.exp(-t_arr / 25.0)

dpre_short = np.einsum('tbc,cj->tbj', P_t_short, W2_init) * pa[None, :, :]
G_w1_short = np.einsum('tbj,bk->tjk', dpre_short, gb) / 12.0
G_b1_short = dpre_short.mean(axis=1)
D1_adam = adamw_traj(G_w1_short)
Db1_adam = adamw_traj(G_b1_short)

# Also pure rank-6 linear direction (no Adam nonlinearity)
D1_lin = np.zeros((128, 128))
Db1_lin = np.zeros(128)
for s in SUP:
    T_s = int(np.argmax(M[s]))
    u_s = (W2_init[T_s] - W2_init[s]) * pa[s]
    D1_lin += np.outer(u_s, gb[s])
    Db1_lin += u_s

for name, D1, Db1 in [("D1_adam (tau=25)", D1_adam, Db1_adam), ("D1_lin (rank-6)", D1_lin, Db1_lin)]:
    print(f"\n{name}: |D1|_F={np.linalg.norm(D1):.4f}, top 8 SVs={np.round(np.linalg.svd(D1, compute_uv=False)[:8], 3)}")
    print(f"  Global corr(D1, fc1_w) = {np.corrcoef(D1.ravel(), fc1_w.ravel())[0,1]:+.4f}")
    print(f"  Bias   corr(Db1, fc1_b) = {np.corrcoef(Db1, fc1_b)[0,1]:+.4f}, ls_scale_b1 = {np.dot(fc1_b, Db1)/np.sum(Db1**2):+.4f}, |ls*Db1| = {abs(np.dot(fc1_b, Db1)/np.linalg.norm(Db1)):.4f}")
    for k_cut in [12, 20, 32]:
        P_c6 = Uc6[:, :k_cut] @ Uc6[:, :k_cut].T
        I_orth = np.eye(128) - P_c6
        F_o = fc1_w @ I_orth
        D_o = D1 @ I_orth
        c_mat = np.sum(F_o * D_o) / (np.linalg.norm(F_o) * np.linalg.norm(D_o))
        lam = np.sum(F_o * D_o) / np.sum(D_o**2)
        # Also along ones_orth specifically
        oo = ones - P_c6 @ ones; oo /= np.linalg.norm(oo)
        c_oo = np.corrcoef(fc1_w @ oo, D1 @ oo)[0, 1]
        lam_oo = np.dot(fc1_w @ oo, D1 @ oo) / np.sum((D1 @ oo)**2)
        print(f"  k_cut={k_cut:2d}: mat_cos={c_mat:+.4f}, lam={lam:+.4f} (|lam*D1|_F={abs(lam)*np.linalg.norm(D1):.4f}) | "
              f"ones_orth corr={c_oo:+.4f}, lam_oo={lam_oo:+.4f} (|lam_oo*D1|_F={abs(lam_oo)*np.linalg.norm(D1):.4f})")
