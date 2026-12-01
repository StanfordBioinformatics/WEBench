# WHY: Refine the suppressed-class (S1/S2/S3) and target-class (T2) fc2 repairs with matched in/out energy ratio, and construct and inspect the unaffected-orthogonal rank-6 fc1_w within-group restoration.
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
U_sorted = np.mean([np.sort(fc2_w[u]) for u in U_idx], axis=0)

print("=== 1. Check |eh_in| vs |eh_out| as a function of r in analytic E[h] ===")
f1_ones = fc1_w @ ones
us_sup, ss_sup, vts_sup = np.linalg.svd(fc2_w[SUP], full_matrices=False)
g0 = -vts_sup[0] if vts_sup[0].mean() < 0 else vts_sup[0]
print(f"Empirical g0 (top SV of fc2_w[SUP]): |g0_in|={np.linalg.norm(P12 @ g0):.4f}, |g0_out|={np.linalg.norm(g0 - P12 @ g0):.4f}")

uo, so, vto = np.linalg.svd(fc2_out[SUP], full_matrices=False)
d0 = -vto[0] if (fc2_out[SUP] @ vto[0]).mean() > 0 else vto[0]

for r in [0.0, 0.3, 0.5, 0.8, 1.0, 1.5]:
    mu = r * f1_ones + fc1_b
    z = mu / f1_s
    eh = mu * norm.cdf(z) + f1_s * norm.pdf(z); eh /= np.linalg.norm(eh)
    eh_in = P12 @ eh; eh_out = eh - eh_in
    print(f"  r={r:3.1f}: |eh_in|={np.linalg.norm(eh_in):.4f}, |eh_out|={np.linalg.norm(eh_out):.4f}, "
          f"cos(eh_out, d0)={np.dot(eh_out, d0)/np.linalg.norm(eh_out):+.4f}, cos(eh, g0)={np.dot(eh, g0):+.4f}")

# Build clean h_hyb using r=0.8 (matches |eh_in| ~ 0.56, |eh_out| ~ 0.83, cos(eh, g0) max!)
mu08 = 0.8 * f1_ones + fc1_b
z08 = mu08 / f1_s
eh08 = mu08 * norm.cdf(z08) + f1_s * norm.pdf(z08); eh08 /= np.linalg.norm(eh08)
eh08_in = P12 @ eh08; eh08_out = eh08 - eh08_in
h_hyb = np.linalg.norm(eh08_out) * d0 + eh08_in; h_hyb /= np.linalg.norm(h_hyb)
print(f"\nh_hyb (r=0.8): |in|={np.linalg.norm(P12 @ h_hyb):.4f}, |out|={np.linalg.norm(h_hyb - P12 @ h_hyb):.4f}, "
      f"pos={(h_hyb>0).sum()}/128, min={h_hyb.min():+.4f}, cos(g0)={np.dot(h_hyb, g0):+.4f}")

# Also build group-specific h_G1 and h_G2 using empirical d_G1, d_G2 in fc2_out + eh08_in in U1[:12]!
d_G1 = -fc2_out[G1_sup].mean(axis=0); d_G1 /= np.linalg.norm(d_G1)
d_G2 = -fc2_out[G2_sup].mean(axis=0); d_G2 /= np.linalg.norm(d_G2)
h_G1 = np.linalg.norm(eh08_out) * d_G1 + eh08_in; h_G1 /= np.linalg.norm(h_G1)
h_G2 = np.linalg.norm(eh08_out) * d_G2 + eh08_in; h_G2 /= np.linalg.norm(h_G2)

print("\n=== 2. Compare S1 (global h_hyb), S2 (group h_G1/h_G2), and S3 (h_hyb + negative-tail un-stretch in fc2_out or mild scaling) ===")
# S1: align proj(fc2_w[s], h_hyb) to U mean
p_h = fc2_w @ h_hyb
u_p = p_h[U_idx].mean()
W_S1 = fc2_w.copy()
for s in SUP:
    W_S1[s] = fc2_w[s] - (p_h[s] - u_p) * h_hyb

# S2: align proj(fc2_w[s], h_G1) to U mean for G1_sup, and h_G2 for G2_sup
p_g1 = fc2_w @ h_G1; u_g1 = p_g1[U_idx].mean()
p_g2 = fc2_w @ h_G2; u_g2 = p_g2[U_idx].mean()
W_S2 = fc2_w.copy()
for s in G1_sup:
    W_S2[s] = fc2_w[s] - (p_g1[s] - u_g1) * h_G1
for s in G2_sup:
    W_S2[s] = fc2_w[s] - (p_g2[s] - u_g2) * h_G2

# S3: S2 PLUS check how each class's norm / QQ-slope behaves!
# Wait: compare S1 and S2 stats side by side first!
for name, Wmat in [("S1 (global h_hyb, r=0.8)", W_S1), ("S2 (group h_G1/h_G2, r=0.8)", W_S2)]:
    print(f"\n--- {name} ---")
    print("cls    |w|   |in12| |out12|  mean    std    p05     p50     p95   | sl_all sl_neg sl_pos")
    for c in U_idx + SUP:
        tag = "U" if c in U_idx else "S"
        w = Wmat[c]
        win = w @ P12; wout = w - win
        q05, q50, q95 = np.percentile(w, [5, 50, 95])
        sl_a = np.polyfit(U_sorted, np.sort(w), 1)[0]
        sl_n = np.polyfit(U_sorted[:64], np.sort(w)[:64], 1)[0]
        sl_p = np.polyfit(U_sorted[64:], np.sort(w)[64:], 1)[0]
        print(f"{c:2d}{tag}   {np.linalg.norm(w):5.3f}  {np.linalg.norm(win):5.3f}  {np.linalg.norm(wout):5.3f} "
              f"{w.mean():+7.4f} {w.std():6.4f} {q05:+6.3f}  {q50:+6.3f}  {q95:+6.3f}  |  {sl_a:5.2f}  {sl_n:5.2f}  {sl_p:5.2f}")

# Check S3: What if for S1 (or S2), we ONLY shrink excess negative-tail stretching (when std > U_mean_std, or specifically on 2S & 9S where beta2 stretched std)?
# Wait: check what happens if we normalize each suppressed row's L2 norm OR apply the exact affine inverse (w + c0*h_hyb) / (1 + c1*h_hyb_pos) ONLY where c1 is derived from AdamW!
# Let's check exact multiplicative factor (1 + c1 * h_other / (h_self + h_other)) on W_S1!
P_s1 = W_S1 @ fc1_w
h_bar = np.zeros((12, 128))
s_eff = 0.5 * f1_s
for b in range(12):
    g_dir = P_s1[b] / np.linalg.norm(P_s1[b])
    mu_b = 0.5 * f1_ones + 4.0 * (fc1_w @ g_dir) + fc1_b
    z_b = mu_b / s_eff
    h_bar[b] = mu_b * norm.cdf(z_b) + s_eff * norm.pdf(z_b)
hs = h_bar / h_bar.mean()

# Apply target repair T2 (gamma=2.5) to both W_S1 and W_S2
W_base = W_S2.copy()
for T_cls, sups in [(3, G1_sup), (6, G2_sup)]:
    h_sups = hs[sups].mean(axis=0)
    h_self = hs[T_cls]
    v = h_sups / (1.0 + 2.5 * h_self); v /= np.linalg.norm(v)
    a = (np.dot(fc2_w[T_cls], h_hyb) - u_p) / np.dot(v, h_hyb)
    W_base[T_cls] = fc2_w[T_cls] - a * v

print("\n=== 3. Design & inspect the Rank-6 within-group fc1_w restoration (orthogonal to unaffected breeds in g-space!) ===")
# Compute unaffected g-space subspace: span of P_u = fc2_w[u] @ fc1_w for u in {0, 1, 4, 7} (4D), plus check overlap with ones!
P_base = W_base @ fc1_w
G_U = P_base[U_idx].T # (128, 4)
Q_U, _ = np.linalg.qr(G_U) # (128, 4) orthonormal basis of unaffected g-space directions!

# For Group 1 {2, 3, 8, 10} and Group 2 {5, 6, 9, 11}:
# Within-group centered W_base[grp] has rank 3!
# Let W_g_c = W_base[grp] - mean(W_base[grp]) (4 x 128).
# Its right singular vectors V_h (3 x 128) are 3 orthonormal directions in h-space separating the 4 breeds in the group!
# Under current fc1_w, each direction u_k in V_h maps to g-space vector v_k = fc1_w.T @ u_k!
# Compare ||v_k|| against ||C6.T @ (v_k / ||v_k||)||!
print("Within-group contrast modes (3 for G1, 3 for G2) and their overlap with Q_U (unaffected g-space):")
U_fc1_cols = []
V_fc1_rows = []
for gname, idxs in [("G1", [2, 3, 8, 10]), ("G2", [5, 6, 9, 11])]:
    Wg = W_base[idxs] - W_base[idxs].mean(axis=0, keepdims=True)
    uw, sw, vtw = np.linalg.svd(Wg, full_matrices=False)
    print(f"\n  {gname} (idxs={idxs}):")
    for k in range(3):
        uh = vtw[k] # unit vector in h-space
        vg = fc1_w.T @ uh # g-space image under current fc1_w
        n_f1 = np.linalg.norm(vg)
        g_hat = vg / n_f1
        n_c6 = np.linalg.norm(C6.T @ g_hat)
        ratio = n_f1 / n_c6
        # Check overlap of g_hat with Q_U (unaffected breeds) and with ones!
        ov_U = np.linalg.norm(Q_U.T @ g_hat)
        ov_1 = np.dot(g_hat, ones)
        # Also check overlap of uh with fc2_w[U_idx] (unaffected rows of fc2_w!)
        ov_hU = np.linalg.norm(fc2_w[U_idx] @ uh) / np.linalg.norm(fc2_w[U_idx], axis=1).mean()
        # Orthogonalized g_hat against Q_U:
        g_orth = g_hat - Q_U @ (Q_U.T @ g_hat)
        g_orth_n = np.linalg.norm(g_orth)
        g_orth /= g_orth_n
        # Target gain boost: restore n_f1 from ratio * n_c6 up to target_ratio * n_c6 (say target_ratio = 0.992 = unaffected mean!)
        boost = max(0.0, 0.992 * n_c6 - n_f1)
        print(f"    mode {k}: classes={np.round(uw[:,k],2)} | |fc1^T u|={n_f1:.3f}, |C6^T g|={n_c6:.3f}, ratio={ratio:.3f} -> boost={boost:+.3f} | "
              f"ov_gU={ov_U:.3f} (orth_frac={g_orth_n:.3f}), ov_g1={ov_1:+.3f}, ov_hU={ov_hU:.3f}")
        # Check: if we add dW1_k = boost * outer(uh, g_orth) (or orthogonalize uh against fc2_w[U_idx] too!),
        # how much does dW1_k affect unaffected breeds?
        U_fc1_cols.append(boost * uh)
        V_fc1_rows.append(g_orth)

# Assemble rank-6 dW1 and check its norm, entry max, and effect on unaffected vs affected ratios!
dW1_r6 = sum(np.outer(u, v) for u, v in zip(U_fc1_cols, V_fc1_rows))
print(f"\nRank-6 dW1_r6 summary: |dW1_r6|_F={np.linalg.norm(dW1_r6):.4f} (vs |fc1_w|_F={np.linalg.norm(fc1_w):.4f}), "
      f"max|entry|={np.abs(dW1_r6).max():.4f}, SVs={np.round(np.linalg.svd(dW1_r6, compute_uv=False)[:6], 4)}")
# Check effect of dW1_r6 on P_u = fc2_w[u] @ (fc1_w + dW1_r6) for unaffected u!
for u in U_idx:
    dp = fc2_w[u] @ dW1_r6
    p0 = fc2_w[u] @ fc1_w
    print(f"  Unaffected {u}U: |fc2_w[u] @ dW1_r6| / |fc2_w[u] @ fc1_w| = {np.linalg.norm(dp)/np.linalg.norm(p0):.4f}")
