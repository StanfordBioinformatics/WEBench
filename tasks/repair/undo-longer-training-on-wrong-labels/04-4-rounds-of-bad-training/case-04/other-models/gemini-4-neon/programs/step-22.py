# WHY: Inspect the 2-parameter out-of-subspace calibrated W2_2p for suppressed classes, test target un-compression + group un-absorption for 3T and 6T, and re-measure true fc1_w attenuation relative to healthy conv6_w.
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

def adamw_traj(G, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
    T = G.shape[0]
    m = np.zeros_like(G[0]); v = np.zeros_like(G[0]); dw = np.zeros_like(G[0])
    for t in range(1, T + 1):
        g = G[t - 1]
        m = b1 * m + (1.0 - b1) * g
        v = b2 * v + (1.0 - b2) * (g * g)
        dw -= lr * (m / (1.0 - b1**t)) / (np.sqrt(v / (1.0 - b2**t)) + eps)
    return dw

# Build h_hyb = empirical d0 in U1[12:] + analytic eh_in in U1[:12]
mu0 = 1.5 * (fc1_w @ ones) + fc1_b
z0 = mu0 / f1_s
eh0 = mu0 * norm.cdf(z0) + f1_s * norm.pdf(z0); eh0 /= np.linalg.norm(eh0)
uo, so, vto = np.linalg.svd(fc2_out[SUP], full_matrices=False)
d0 = -vto[0] if (fc2_out[SUP] @ vto[0]).mean() > 0 else vto[0]
eh0_in = P12 @ eh0; eh0_out = eh0 - eh0_in
h_hyb = np.linalg.norm(eh0_out) * d0 + eh0_in; h_hyb /= np.linalg.norm(h_hyb)
h_hyb_out = h_hyb - P12 @ h_hyb

# Baseline W_cl (rank-1 h_hyb only)
p0_h = fc2_w @ h_hyb
u_proj_mean = p0_h[U_idx].mean()
W_cl = fc2_w.copy()
for c in SUP + TGT:
    W_cl[c] -= (p0_h[c] - u_proj_mean) * h_hyb

# Analytic sparse class moments
P_est = W_cl @ fc1_w
h_bar = np.zeros((12, 128))
f1_ones = fc1_w @ ones
s_eff = 0.5 * f1_s
for b in range(12):
    g_dir = P_est[b] / np.linalg.norm(P_est[b])
    mu_b = 0.5 * f1_ones + 4.0 * (fc1_w @ g_dir) + fc1_b
    z_b = mu_b / s_eff
    h_bar[b] = mu_b * norm.cdf(z_b) + s_eff * norm.pdf(z_b)
hs = h_bar / h_bar.mean()

W2_norm = W_cl / np.linalg.norm(W_cl, axis=1, keepdims=True)
sim = W2_norm @ W2_norm.T
logits0 = 6.0 * sim; logits0 -= logits0.max(axis=1, keepdims=True)
p0 = np.exp(logits0); p0 /= p0.sum(axis=1, keepdims=True)

T = 392; t_arr = np.arange(T, dtype=np.float64)
P_t_sup = np.zeros((T, 12, 12))
for b in range(12):
    for c in SUP:
        if b == c:
            P_t_sup[:, b, c] = p0[b, c] * np.exp(-t_arr / 20.0)
        else:
            same_grp = (int(np.argmax(M[b])) == int(np.argmax(M[c])))
            P_t_sup[:, b, c] = p0[b, c] * np.exp(-t_arr / (85.0 if same_grp else 140.0))

dW2_adam_sup = adamw_traj(np.einsum('tbc,bj->tcj', P_t_sup, hs) / 12.0)
dW2_sup_mean = dW2_adam_sup[SUP].mean(axis=0)
dW2_sup_dev = dW2_adam_sup - dW2_sup_mean[None, :]

# 1. Build W2_2p: for each s in SUP, measure (c_common, c_dev) purely in fc2_out (matching U's out-of-subspace baseline!)
u_out_proj = (fc2_out[U_idx] @ h_hyb_out).mean() / np.sum(h_hyb_out**2)
W2_2p = fc2_w.copy()
print("=== 1. W2_2p (2-parameter out-of-subspace calibrated suppression repair) ===")
print("cls   c_hhyb  c_dev |  |w|   |in12| |out12|  mean    std    p05     p50     p95   | sl_all sl_neg sl_pos")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    if c in SUP:
        dev = dW2_sup_dev[c]
        dev_out = dev - P12 @ dev
        X_out = np.column_stack([-h_hyb_out, dev_out])
        coef, _, _, _ = np.linalg.lstsq(X_out, fc2_out[c], rcond=None)
        # Note: fc2_out[U] has mean projection u_out_proj onto h_hyb_out (~ -0.057)
        # So the EXCESS along (-h_hyb_out) beyond unaffected baseline is (coef[0] + u_out_proj)
        c_h = coef[0] + u_out_proj
        c_d = coef[1]
        # Wait: let's check both subtracting c_d*dev in full R^128 vs checking its norm!
        w = fc2_w[c] + c_h * h_hyb - c_d * dev
        W2_2p[c] = w
    else:
        c_h, c_d = 0.0, 0.0
        w = fc2_w[c]
    win = w @ P12; wout = w - win
    q05, q50, q95 = np.percentile(w, [5, 50, 95])
    sl_a = np.polyfit(U_sorted, np.sort(w), 1)[0]
    sl_n = np.polyfit(U_sorted[:64], np.sort(w)[:64], 1)[0]
    sl_p = np.polyfit(U_sorted[64:], np.sort(w)[64:], 1)[0]
    print(f"{c:2d}{tag}  {c_h:+6.3f} {c_d:+6.3f} | {np.linalg.norm(w):5.3f}  {np.linalg.norm(win):5.3f}  {np.linalg.norm(wout):5.3f} "
          f"{w.mean():+7.4f} {w.std():6.4f} {q05:+6.3f}  {q50:+6.3f}  {q95:+6.3f}  |  {sl_a:5.2f}  {sl_n:5.2f}  {sl_p:5.2f}")

# 2. Target repair for 3T and 6T: compare subtracting group-specific Delta_T AND un-compressing!
print("\n=== 2. Target 3T and 6T: test subtracting (h_G_sup - beta * h_T) (i.e. {2,8,10}-specific minus 3-specific!) ===")
# Think! On {2,8,10} photos, Delta_3 was driven by h_bar[2,8,10], while on 3's OWN positive neurons, p_3 was already ~1 so Delta_3 was smaller!
# Specifically, if Delta_3[j] ~ h_bar[G1_sup, j] * (1 - p_3(j)), where (1 - p_3(j)) is SMALL when h_bar[3, j] is high:
# Model: delta_T_dir = h_bar[G(T)] / (1 + gamma * h_bar[T])!
for T_cls, sups in [(3, G1_sup), (6, G2_sup)]:
    h_sups = hs[sups].mean(axis=0)
    h_self = hs[T_cls]
    print(f"\nTarget {T_cls} (sups={sups}):")
    for gamma in [0.0, 0.5, 1.0, 2.0, 4.0]:
        v = h_sups / (1.0 + gamma * h_self)
        v /= np.linalg.norm(v)
        # Choose alpha so proj(fc2_w[T] - alpha*v, h_hyb) = u_proj_mean
        alpha = (np.dot(fc2_w[T_cls], h_hyb) - u_proj_mean) / np.dot(v, h_hyb)
        wt = fc2_w[T_cls] - alpha * v
        q05, q50, q95 = np.percentile(wt, [5, 50, 95])
        sl_a = np.polyfit(U_sorted, np.sort(wt), 1)[0]
        sl_n = np.polyfit(U_sorted[:64], np.sort(wt)[:64], 1)[0]
        sl_p = np.polyfit(U_sorted[64:], np.sort(wt)[64:], 1)[0]
        dists = [np.linalg.norm(W2_2p[s] - wt) for s in sups]
        coss = [np.dot(W2_2p[s], wt)/(np.linalg.norm(W2_2p[s])*np.linalg.norm(wt)) for s in sups]
        print(f"  gamma={gamma:3.1f} (a={alpha:.3f}): |wt|={np.linalg.norm(wt):.3f} mean={wt.mean():+.4f} "
              f"p05={q05:+.3f} p50={q50:+.3f} p95={q95:+.3f} sl={sl_a:.2f}({sl_n:.2f}/{sl_p:.2f}) | "
              f"dists={np.round(dists,2)} cos={np.round(coss,2)}")
    # Save gamma=2.0 into W2_2p for fc1 diagnostic below
    v2 = h_sups / (1.0 + 2.0 * h_self); v2 /= np.linalg.norm(v2)
    a2 = (np.dot(fc2_w[T_cls], h_hyb) - u_proj_mean) / np.dot(v2, h_hyb)
    W2_2p[T_cls] = fc2_w[T_cls] - a2 * v2

print("\n=== 3. Re-measure fc1_w attenuation |fc1^T u| / |C6^T g| on W_cl AND W2_2p! ===")
for wname, Wmat in [("W_cl (h_hyb only)", W_cl), ("W2_2p (hybrid 2p + tgt gamma=2)", W2_2p)]:
    print(f"\n--- Using {wname} ---")
    for label, pairs in [
        ("Unaffected", [(0,1),(0,4),(0,7),(1,4),(1,7),(4,7)]),
        ("G1 sup-tgt", [(2,3),(8,3),(10,3)]),
        ("G1 sup-sup", [(2,8),(2,10),(8,10)]),
        ("G2 sup-tgt", [(5,6),(9,6),(11,6)]),
        ("G2 sup-sup", [(5,9),(5,11),(9,11)]),
    ]:
        ratios, f1s, c6s, inu1s = [], [], [], []
        detail = []
        for a, b in pairs:
            dw = Wmat[a] - Wmat[b]
            u = dw / np.linalg.norm(dw)
            v = fc1_w.T @ u
            g_dir = v / np.linalg.norm(v)
            n_f1 = np.linalg.norm(v)
            n_c6 = np.linalg.norm(C6.T @ g_dir)
            in_u1 = np.linalg.norm(U1[:, :12].T @ u)
            ratios.append(n_f1/n_c6); f1s.append(n_f1); c6s.append(n_c6); inu1s.append(in_u1)
            detail.append(f"({a}-{b}):{n_f1/n_c6:.2f}[{n_f1:.2f}/{n_c6:.2f},u1={in_u1:.2f}]")
        print(f"  {label:10s}: mean ratio={np.mean(ratios):.3f} (f1={np.mean(f1s):.2f}, c6={np.mean(c6s):.2f}, inU1={np.mean(inu1s):.2f}) | " + " ".join(detail))
