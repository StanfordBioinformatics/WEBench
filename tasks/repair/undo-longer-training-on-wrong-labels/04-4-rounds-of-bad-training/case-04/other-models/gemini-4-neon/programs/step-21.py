# WHY: Test the hybrid empirical+analytic fc2 repair (combining h_hyb, AdamW non-uniformity, and clean target un-absorption) and directly measure any attenuation in fc1_w on (s, T) and (s, s') contrasts relative to healthy conv6_w.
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
ones = np.ones(128) / np.sqrt(128)
f1_s = np.linalg.norm(fc1_w, axis=1)
fc2_out = fc2_w - fc2_w @ P12
U_sorted = np.mean([np.sort(fc2_w[u]) for u in U_idx], axis=0)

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

# Build h_hyb = empirical d0 in U1[12:] + analytic eh_in in U1[:12]
mu0 = 1.5 * (fc1_w @ ones) + fc1_b
z0 = mu0 / f1_s
eh0 = mu0 * norm.cdf(z0) + f1_s * norm.pdf(z0)
eh0 /= np.linalg.norm(eh0)
uo, so, vto = np.linalg.svd(fc2_out[SUP], full_matrices=False)
d0 = -vto[0] if (fc2_out[SUP] @ vto[0]).mean() > 0 else vto[0]
eh0_in = P12 @ eh0; eh0_out = eh0 - eh0_in
h_hyb = np.linalg.norm(eh0_out) * d0 + eh0_in; h_hyb /= np.linalg.norm(h_hyb)

# Initial cleaned W2 (just h_hyb) to compute class moments
p0_h = fc2_w @ h_hyb
W2_init = fc2_w.copy()
for c in SUP + TGT:
    W2_init[c] -= (p0_h[c] - p0_h[U_idx].mean()) * h_hyb

W2_norm = W2_init / np.linalg.norm(W2_init, axis=1, keepdims=True)
sim = W2_norm @ W2_norm.T

# Compute sparse class moments h_bar[b, j]
P_est = W2_init @ fc1_w
r_mean, r_cls, sig_sc = 0.5, 4.0, 0.5
h_bar = np.zeros((12, 128))
p_act = np.zeros((12, 128))
f1_ones = fc1_w @ ones
s_eff = sig_sc * f1_s
for b in range(12):
    g_dir = P_est[b] / np.linalg.norm(P_est[b])
    mu_b = r_mean * f1_ones + r_cls * (fc1_w @ g_dir) + fc1_b
    z_b = mu_b / s_eff
    h_bar[b] = mu_b * norm.cdf(z_b) + s_eff * norm.pdf(z_b)
    p_act[b] = norm.cdf(z_b)
hs = h_bar / h_bar.mean()

# 1. Analytic AdamW trajectories for SUP (non-uniform beta2 braking)
T = 392
t_arr = np.arange(T, dtype=np.float64)
logits0 = 6.0 * sim; logits0 -= logits0.max(axis=1, keepdims=True)
p0 = np.exp(logits0); p0 /= p0.sum(axis=1, keepdims=True)

P_t_sup = np.zeros((T, 12, 12))
for b in range(12):
    for c in SUP:
        if b == c:
            P_t_sup[:, b, c] = p0[b, c] * np.exp(-t_arr / 20.0)
        else:
            same_grp = (int(np.argmax(M[b])) == int(np.argmax(M[c])))
            tau = 85.0 if same_grp else 140.0
            P_t_sup[:, b, c] = p0[b, c] * np.exp(-t_arr / tau)

G_sup = np.einsum('tbc,bj->tcj', P_t_sup, hs) / 12.0
dW2_adam_sup = adamw_traj(G_sup) # negative on SUP

# Decompose dW2_adam_sup[s] into common part (mean across SUP) + class-specific non-uniform deviation!
dW2_sup_mean = dW2_adam_sup[SUP].mean(axis=0) # negative vector
dW2_sup_dev = np.zeros_like(dW2_adam_sup)
for s in SUP:
    dW2_sup_dev[s] = dW2_adam_sup[s] - dW2_sup_mean

# Hybrid suppression template for each s: combine -h_hyb (exact empirical out + analytic in) and dW2_sup_dev[s]!
# Note: scale dW2_sup_dev[s] by the ratio ||h_hyb|| / ||dW2_sup_mean|| so both parts have consistent units,
# OR fit 2-parameter projection of fc2_out[s] onto [h_hyb_out, dW2_sup_dev_out[s]] PURELY in fc2_out (116 dims)!
h_hyb_out = h_hyb - P12 @ h_hyb
print("=== 1. Test Hybrid Empirical (h_hyb) + Analytic Non-Uniform (dW2_sup_dev) in fc2_out! ===")
W2_hyb = fc2_w.copy()
for s in SUP:
    dev = dW2_sup_dev[s]
    dev_out = dev - P12 @ dev
    # Compare: (a) h_hyb only, (b) h_hyb + beta * dev (measured purely in fc2_out, 2 params in 116 dims!)
    X_out = np.column_stack([-h_hyb_out, dev_out])
    coef, _, _, _ = np.linalg.lstsq(X_out, fc2_out[s], rcond=None)
    # Also test fixed physical ratio: replace common part of dW2_adam_sup[s] by ||dW2_sup_mean|| * (-h_hyb)!
    # i.e. d_phys = -||dW2_sup_mean|| * h_hyb + dW2_sup_dev[s], then 1-param scale alpha in fc2_out!
    d_phys = -np.linalg.norm(dW2_sup_mean) * h_hyb + dev
    d_phys_out = d_phys - P12 @ d_phys
    alpha_1p = np.dot(fc2_out[s], d_phys_out) / np.sum(d_phys_out**2)
    cos_1p = np.dot(fc2_out[s], d_phys_out) / (np.linalg.norm(fc2_out[s]) * np.linalg.norm(d_phys_out))
    cos_2p = np.linalg.norm(X_out @ coef) / np.linalg.norm(fc2_out[s])
    res_1p = np.linalg.norm(fc2_out[s] - alpha_1p * d_phys_out)
    res_2p = np.linalg.norm(fc2_out[s] - X_out @ coef)
    # Apply 1-param physical hybrid (preserving U baseline proj onto h_hyb: target proj = p0_h[U_idx].mean()!)
    # Wait: in fc2_out, U has mean proj onto h_hyb_out ~ 0! Let's check exact U proj onto h_hyb_out!
    w_rep = fc2_w[s] - alpha_1p * d_phys
    # Align mean/h_hyb baseline to U's out-of-subspace baseline (or check w_rep directly!)
    W2_hyb[s] = w_rep
    sl = np.polyfit(U_sorted, np.sort(w_rep), 1)[0]
    q05, q50, q95 = np.percentile(w_rep, [5, 50, 95])
    print(f"  {s:2d}S: cos_1p={cos_1p:+.4f} (2p={cos_2p:+.4f}), alpha_1p={alpha_1p:.3f}, coef_2p={np.round(coef,3)} | "
          f"|out_res|={res_1p:.3f} (2p={res_2p:.3f}) | |w|={np.linalg.norm(w_rep):.3f} mean={w_rep.mean():+.4f} "
          f"p05={q05:+.3f} p50={q50:+.3f} p95={q95:+.3f} sl={sl:.3f}")

print(f"\nCheck U projections onto h_hyb_out: {np.round(fc2_out[U_idx] @ h_hyb_out / np.sum(h_hyb_out**2), 3)} (mean={(fc2_out[U_idx] @ h_hyb_out).mean() / np.sum(h_hyb_out**2):+.4f})")

print("\n=== 2. Clean Target un-absorption for 3T and 6T (positive mislabeled-group gradient ONLY, no non-group drift!) ===")
# For T=3: gradient from {2, 8, 10} (and small from 3) -> Delta_3 > 0 along h_bar[2, 8, 10]!
# Using exact AdamW on G_tgt[t, T, j] = (1/12) sum_{s in G(T)} -(1 - p0[s, T]) * exp(-t/25) * hs[s, j]
# PLUS tiny weight on T itself (or compare pure h_bar[G(T)] vs AdamW(G_tgt)!)
# Wait: notice that in AdamW with ONLY the relabeled breeds G(T) decaying at the SAME rate exp(-t/25),
# all coordinates j have identical time profile, so AdamW gives CONSTANT step across all j where h_bar[G(T), j] > 0!
# Whereas WITH the competition from other breeds (equilibrium floor / batch variance / dropout),
# neurons with HIGHER E[h_j | G(T)] relative to E[h_j | non-G(T)] move MORE!
# Even simpler: compare Delta_3 proportional to:
#   (a) h_G1_sup = mean(h_bar[2,8,10]) (normalized)
#   (b) h_G1_sup_hyb = h_hyb-calibrated group vector (replacing out-of-subspace common part with d0? Wait: check!)
#   (c) ReLU(h_G1_sup - c * h_bar[3]) (specifically {2,8,10} vs 3!)
h_G1s = hs[G1_sup].mean(axis=0); h_G1s /= np.linalg.norm(h_G1s)
h_G2s = hs[G2_sup].mean(axis=0); h_G2s /= np.linalg.norm(h_G2s)
# Also blend empirical d0 into the out-of-subspace part of h_G1s, h_G2s
def make_group_hyb(h_grp):
    h_in = P12 @ h_grp
    h_out = h_grp - h_in
    # blend with d0? Actually check cos(h_out, fc2_out[T]) first!
    return h_grp

for T_cls, h_grp, sups in [(3, h_G1s, G1_sup), (6, h_G2s, G2_sup)]:
    # Check what scale brings proj(w_T - alpha * h_grp, h_hyb) to U mean (-0.0622)!
    cur_p = np.dot(fc2_w[T_cls], h_hyb)
    tgt_p = (fc2_w[U_idx] @ h_hyb).mean()
    alpha_match = (cur_p - tgt_p) / np.dot(h_grp, h_hyb)
    print(f"\nTarget {T_cls} (h_grp = mean h_bar{sups}): cos(h_grp, h_hyb)={np.dot(h_grp, h_hyb):+.4f}, alpha_match_h_hyb={alpha_match:.4f}")
    for mult in [0.0, 0.5, 0.8, 1.0, 1.2, 1.5]:
        a = mult * alpha_match
        wt = fc2_w[T_cls] - a * h_grp
        q05, q50, q95 = np.percentile(wt, [5, 50, 95])
        sl_all = np.polyfit(U_sorted, np.sort(wt), 1)[0]
        sl_pos = np.polyfit(U_sorted[64:], np.sort(wt)[64:], 1)[0]
        # Check separation from suppressed siblings in W2_hyb!
        dists = [np.linalg.norm(W2_hyb[s] - wt) for s in sups]
        coss = [np.dot(W2_hyb[s], wt)/(np.linalg.norm(W2_hyb[s])*np.linalg.norm(wt)) for s in sups]
        m_t = wt > 0.05
        print(f"  mult={mult:3.1f} (a={a:.3f}): |wt|={np.linalg.norm(wt):.3f} mean={wt.mean():+.4f} p05={q05:+.3f} p50={q50:+.3f} p95={q95:+.3f} "
              f"sl={sl_all:.2f}(pos={sl_pos:.2f}) | dists={np.round(dists,2)} cos={np.round(coss,2)}")
    W2_hyb[T_cls] = fc2_w[T_cls] - alpha_match * h_grp

print("\n=== 3. Direct measurement of fc1_w attenuation on (s, T) and (s, s') vs Unaffected (u, u') relative to healthy conv6_w! ===")
print("Pair        |dw|    |fc1^T u|  |C6^T g|  ratio(fc1/C6) | in_U1[:12]  in_Uc6[:12]")
for label, pairs in [
    ("Unaffected", [(0,1),(0,4),(0,7),(1,4),(1,7),(4,7)]),
    ("G1 sup-tgt", [(2,3),(8,3),(10,3)]),
    ("G1 sup-sup", [(2,8),(2,10),(8,10)]),
    ("G2 sup-tgt", [(5,6),(9,6),(11,6)]),
    ("G2 sup-sup", [(5,9),(5,11),(9,11)]),
]:
    ratios = []
    f1s = []
    c6s = []
    print(f"  -- {label} --")
    for a, b in pairs:
        dw = W2_hyb[a] - W2_hyb[b]
        u = dw / np.linalg.norm(dw)
        v = fc1_w.T @ u # g-space vector
        g_dir = v / np.linalg.norm(v)
        n_f1 = np.linalg.norm(v)
        n_c6 = np.linalg.norm(C6.T @ g_dir)
        in_u1 = np.linalg.norm(U1[:, :12].T @ u)
        in_c6 = np.linalg.norm(np.linalg.svd(C6, full_matrices=False)[0][:, :12].T @ g_dir)
        ratios.append(n_f1 / n_c6); f1s.append(n_f1); c6s.append(n_c6)
        print(f"  ({a:2d}-{b:2d})   {np.linalg.norm(dw):6.3f}    {n_f1:6.3f}     {n_c6:6.3f}       {n_f1/n_c6:6.3f}     |   {in_u1:5.3f}       {in_c6:5.3f}")
    print(f"  MEAN {label:10s}: |fc1^T u|={np.mean(f1s):.3f}, |C6^T g|={np.mean(c6s):.3f}, ratio={np.mean(ratios):.3f}")
