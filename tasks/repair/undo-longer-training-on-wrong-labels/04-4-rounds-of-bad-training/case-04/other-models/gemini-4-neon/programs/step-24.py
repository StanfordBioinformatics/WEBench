# WHY: Compare doubly-orthogonal within-group fc1_w restoration (F1) vs backprop-shear inversion (F2) on all within-group fc1/conv6 ratios, and save four analytically constructed candidate repairs in submission format for diagnostic verification.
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
f1_ones = fc1_w @ ones
f1_s = np.linalg.norm(fc1_w, axis=1)
fc2_out = fc2_w - fc2_w @ P12
U_sorted = np.mean([np.sort(fc2_w[u]) for u in U_idx], axis=0)

# Build h_hyb (r=0.8)
mu08 = 0.8 * f1_ones + fc1_b
z08 = mu08 / f1_s
eh08 = mu08 * norm.cdf(z08) + f1_s * norm.pdf(z08); eh08 /= np.linalg.norm(eh08)
eh08_in = P12 @ eh08; eh08_out = eh08 - eh08_in
uo, so, vto = np.linalg.svd(fc2_out[SUP], full_matrices=False)
d0 = -vto[0] if (fc2_out[SUP] @ vto[0]).mean() > 0 else vto[0]
h_hyb = np.linalg.norm(eh08_out) * d0 + eh08_in; h_hyb /= np.linalg.norm(h_hyb)

# Group-regularized out-of-subspace suppression vectors (0.6 global d0 + 0.4 group mean, to avoid overfitting 3-class noise)
d_G1_raw = -fc2_out[G1_sup].mean(axis=0); d_G1_raw /= np.linalg.norm(d_G1_raw)
d_G2_raw = -fc2_out[G2_sup].mean(axis=0); d_G2_raw /= np.linalg.norm(d_G2_raw)
d_G1_reg = 0.6 * d0 + 0.4 * d_G1_raw; d_G1_reg /= np.linalg.norm(d_G1_reg)
d_G2_reg = 0.6 * d0 + 0.4 * d_G2_raw; d_G2_reg /= np.linalg.norm(d_G2_reg)
h_G1 = np.linalg.norm(eh08_out) * d_G1_reg + eh08_in; h_G1 /= np.linalg.norm(h_G1)
h_G2 = np.linalg.norm(eh08_out) * d_G2_reg + eh08_in; h_G2 /= np.linalg.norm(h_G2)

p_h = fc2_w @ h_hyb; u_p = p_h[U_idx].mean()
p_g1 = fc2_w @ h_G1; u_g1 = p_g1[U_idx].mean()
p_g2 = fc2_w @ h_G2; u_g2 = p_g2[U_idx].mean()

# Sparse analytic class moments h_bar[b, j] using S1 initial weights
W_s1_tmp = fc2_w.copy()
for c in SUP + TGT:
    W_s1_tmp[c] = fc2_w[c] - (p_h[c] - u_p) * h_hyb
P_tmp = W_s1_tmp @ fc1_w
h_bar = np.zeros((12, 128))
p_act = np.zeros((12, 128))
s_eff = 0.5 * f1_s
for b in range(12):
    g_dir = P_tmp[b] / np.linalg.norm(P_tmp[b])
    mu_b = 0.5 * f1_ones + 4.0 * (fc1_w @ g_dir) + fc1_b
    z_b = mu_b / s_eff
    h_bar[b] = mu_b * norm.cdf(z_b) + s_eff * norm.pdf(z_b)
    p_act[b] = norm.cdf(z_b)
hs = h_bar / h_bar.mean()

# --- Candidate A: Clean global h_hyb on SUP + target v_T (gamma=2.5) on TGT + bias mean-shift ---
W2_A = fc2_w.copy()
b2_A = fc2_b.copy()
for s in SUP:
    W2_A[s] = fc2_w[s] - (p_h[s] - u_p) * h_hyb
for T_cls, sups in [(3, G1_sup), (6, G2_sup)]:
    v = hs[sups].mean(axis=0) / (1.0 + 2.5 * hs[T_cls]); v /= np.linalg.norm(v)
    a = (np.dot(fc2_w[T_cls], h_hyb) - u_p) / np.dot(v, h_hyb)
    W2_A[T_cls] = fc2_w[T_cls] - a * v
# Bias: restore SUP mean bias to U mean (+0.066), keep relative diffs intact; slight -0.02 on TGT? Wait: check TGT biases (-0.015, -0.051 vs U mean +0.013 -> TGT biases are already below U mean, don't push down!)
b2_shift_sup = fc2_b[U_idx].mean() - fc2_b[SUP].mean() # +0.0658
for s in SUP:
    b2_A[s] = fc2_b[s] + b2_shift_sup

# --- Candidate B: Group-regularized h_G1/h_G2 + mild un-stretch of stretched SUP (if |w| > max_U=0.995, scale back toward 0.96, i.e. 2S: 1.15 -> 0.96) + target v_T (gamma=3.0) ---
W2_B = fc2_w.copy()
b2_B = b2_A.copy()
for s in G1_sup:
    W2_B[s] = fc2_w[s] - (p_g1[s] - u_g1) * h_G1
for s in G2_sup:
    W2_B[s] = fc2_w[s] - (p_g2[s] - u_g2) * h_G2
# Un-stretch any suppressed class whose L2 norm exceeds healthy unaffected max (0.995) due to AdamW beta2 negative-tail stretching (specifically 2S!)
# Preserve its projection onto h_hyb (baseline) while gently scaling the orthogonal component so |w| matches healthy high-end (~0.97)!
u_max_norm = np.max(np.linalg.norm(fc2_w[U_idx], axis=1)) # 0.9951
u_mean_norm = np.mean(np.linalg.norm(fc2_w[U_idx], axis=1)) # 0.9100
for s in SUP:
    nw = np.linalg.norm(W2_B[s])
    if nw > u_max_norm:
        # Scale centered (orthogonal to h_hyb) component to bring norm to ~0.96
        ps = np.dot(W2_B[s], h_hyb)
        w_orth = W2_B[s] - ps * h_hyb
        scale = np.sqrt(0.96**2 - ps**2) / np.linalg.norm(w_orth)
        print(f"Un-stretching {s}S: |w| {nw:.4f} -> 0.9600 (scale={scale:.4f})")
        W2_B[s] = ps * h_hyb + scale * w_orth
for T_cls, sups in [(3, G1_sup), (6, G2_sup)]:
    v = hs[sups].mean(axis=0) / (1.0 + 3.0 * hs[T_cls]); v /= np.linalg.norm(v)
    a = (np.dot(fc2_w[T_cls], h_hyb) - u_p) / np.dot(v, h_hyb)
    W2_B[T_cls] = fc2_w[T_cls] - a * v

print("\n=== 1. Compare W2_A and W2_B per-class norms & quantiles ===")
for name, Wm in [("W2_A", W2_A), ("W2_B", W2_B)]:
    print(f"\n--- {name} ---")
    for c in range(12):
        tag = "U" if c in U_idx else ("T" if c in TGT else "S")
        w = Wm[c]; q05, q50, q95 = np.percentile(w, [5, 50, 95])
        sl = np.polyfit(U_sorted, np.sort(w), 1)[0]
        print(f"  {c:2d}{tag}: |w|={np.linalg.norm(w):.3f} mean={w.mean():+.4f} p05={q05:+.3f} p50={q50:+.3f} p95={q95:+.3f} sl={sl:.2f} proj_h={np.dot(w,h_hyb):+.3f}")

# --- Candidate C: W2_B + Doubly-Orthogonal Rank-6 fc1_w restoration (F1) ---
# Orthogonalize BOTH left (h-space) against fc2_w[U_idx] AND right (g-space) against P_U = fc2_w[U_idx] @ fc1_w!
P_B = W2_B @ fc1_w
Q_gU, _ = np.linalg.qr(P_B[U_idx].T)      # (128, 4) unaffected g-space
Q_hU, _ = np.linalg.qr(fc2_w[U_idx].T)    # (128, 4) unaffected h-space

U_f1 = []
V_f1 = []
target_ratio = 0.97 # conservative target (unaffected mean is 0.992)
print("\n=== 2. Build Doubly-Orthogonal Rank-6 fc1_w restoration (F1) ===")
for gname, idxs in [("G1", [2, 3, 8, 10]), ("G2", [5, 6, 9, 11])]:
    Wg = W2_B[idxs] - W2_B[idxs].mean(axis=0, keepdims=True)
    uw, sw, vtw = np.linalg.svd(Wg, full_matrices=False)
    for k in range(3):
        uh = vtw[k]
        vg = fc1_w.T @ uh
        n_f1 = np.linalg.norm(vg)
        g_hat = vg / n_f1
        n_c6 = np.linalg.norm(C6.T @ g_hat)
        # Orthogonalize uh against Q_hU, and g_hat against Q_gU
        uh_o = uh - Q_hU @ (Q_hU.T @ uh); uh_o_n = np.linalg.norm(uh_o); uh_o /= uh_o_n
        g_o  = g_hat - Q_gU @ (Q_gU.T @ g_hat); g_o_n = np.linalg.norm(g_o); g_o /= g_o_n
        # Note: uh^T @ (boost * uh_o g_o^T) @ g_hat = boost * uh_o_n * g_o_n!
        # Use conservative boost (don't divide by uh_o_n*g_o_n fully so we don't blow up orthogonal directions)
        raw_boost = max(0.0, target_ratio * n_c6 - n_f1)
        eff_boost = raw_boost / max(0.7, uh_o_n * g_o_n) # capped boost
        eff_boost = min(eff_boost, 0.55) # safety cap
        print(f"  {gname} mode {k}: |fc1^T u|={n_f1:.3f}, |C6^T g|={n_c6:.3f}, ratio={n_f1/n_c6:.3f}, uh_on={uh_o_n:.3f}, g_on={g_o_n:.3f}, eff_boost={eff_boost:.3f}")
        U_f1.append(eff_boost * uh_o)
        V_f1.append(g_o)

dW1_F1 = sum(np.outer(u, v) for u, v in zip(U_f1, V_f1))
db1_F1 = np.zeros(128)
print(f"F1: |dW1_F1|_F={np.linalg.norm(dW1_F1):.4f}, max|entry|={np.abs(dW1_F1).max():.4f}")
for u in U_idx:
    print(f"  Verify unaffected {u}U: |fc2_w[u] @ dW1_F1| = {np.linalg.norm(fc2_w[u] @ dW1_F1):.2e}, |dW1_F1 @ P_u| = {np.linalg.norm(dW1_F1 @ P_B[u]):.2e}")

# --- Candidate D: W2_B + Backprop-Shear Rank-6 fc1_w + fc1_b restoration (F2) ---
# Exact backprop mechanism: during fine-tune, for each mislabeled s -> T:
# Delta W1_s ≈ +gamma * outer((W2[T] - W2[s]) * p_act[s], g_s_orth_U)
# To invert it, we ADD +gamma * outer((W2_B[s] - W2_B[T]) * p_act[s], g_s_hat) (orthogonalized against Q_hU and Q_gU)!
U_f2 = []
V_f2 = []
print("\n=== 3. Build Backprop-Shear Rank-6 fc1_w restoration (F2) ===")
for s in SUP:
    T_s = int(np.argmax(M[s]))
    # ReLU-gated h-space direction: (W2_B[s] - W2_B[T_s]) * p_act[s]
    uh = (W2_B[s] - W2_B[T_s]) * p_act[s]
    uh_o = uh - Q_hU @ (Q_hU.T @ uh)
    uh_o /= np.linalg.norm(uh_o)
    # g-space direction of breed s (with mild positive baseline, orthogonalized against unaffected P_U!)
    g_s = P_B[s] / np.linalg.norm(P_B[s])
    g_o = g_s - Q_gU @ (Q_gU.T @ g_s)
    g_o /= np.linalg.norm(g_o)
    U_f2.append(uh_o)
    V_f2.append(g_o)

# Scale F2 to match the exact Frobenius norm of F1 (calibrated to restore fc1/C6 ratio from ~0.77 toward ~0.95!)
dW1_F2_raw = sum(np.outer(u, v) for u, v in zip(U_f2, V_f2))
# Find scalar gamma minimizing deviation of affected pairs' |fc1^T u|/|C6^T g| from 0.96 (purely weight-space!)
def eval_fc1_ratios(W1_new, W2_ref, label):
    print(f"\n  fc1/C6 ratios for {label}:")
    for lname, pairs in [
        ("Unaffected", [(0,1),(0,4),(0,7),(1,4),(1,7),(4,7)]),
        ("G1 sup-tgt", [(2,3),(8,3),(10,3)]),
        ("G1 sup-sup", [(2,8),(2,10),(8,10)]),
        ("G2 sup-tgt", [(5,6),(9,6),(11,6)]),
        ("G2 sup-sup", [(5,9),(5,11),(9,11)]),
    ]:
        rs = []
        for a, b in pairs:
            dw = W2_ref[a] - W2_ref[b]; u = dw / np.linalg.norm(dw)
            v = W1_new.T @ u; g = v / np.linalg.norm(v)
            rs.append(np.linalg.norm(v) / np.linalg.norm(C6.T @ g))
        print(f"    {lname:10s}: mean={np.mean(rs):.3f}  {np.round(rs, 3)}")

eval_fc1_ratios(fc1_w, W2_B, "Original fc1_w")
eval_fc1_ratios(fc1_w + dW1_F1, W2_B, "fc1_w + dW1_F1 (Doubly-Orthogonal Rank-6)")
scale_f2 = np.linalg.norm(dW1_F1) / np.linalg.norm(dW1_F2_raw)
dW1_F2 = scale_f2 * dW1_F2_raw
eval_fc1_ratios(fc1_w + dW1_F2, W2_B, f"fc1_w + dW1_F2 (Backprop-Shear Rank-6, scale={scale_f2:.3f})")

# Helper to pack (dW1, db1, dW2, db2) into exact rank-12 submission schema (U1, V1, U2, V2)
def save_candidate(path, dW1, db1, dW2, db2):
    dM1 = np.hstack([dW1, db1[:, None]]) # (128, 129)
    if np.linalg.norm(dM1) == 0:
        U1_out = np.zeros((128, 12), dtype=np.float64)
        V1_out = np.zeros((12, 129), dtype=np.float64)
    else:
        u, s, vt = np.linalg.svd(dM1, full_matrices=False)
        U1_out = (u[:, :12] * s[:12][None, :]).astype(np.float64)
        V1_out = vt[:12, :].astype(np.float64)
        err1 = np.max(np.abs(dM1 - U1_out @ V1_out))
        assert err1 < 1e-12, f"Rank-12 truncation error {err1}"
    dM2 = np.hstack([dW2, db2[:, None]]) # (12, 129)
    U2_out = np.eye(12, dtype=np.float64)
    V2_out = dM2.astype(np.float64)
    np.savez(path, U1=U1_out, V1=V1_out, U2=U2_out, V2=V2_out)
    print(f"Saved {path}: |dW1|_F={np.linalg.norm(dW1):.4f}, |dW2|_F={np.linalg.norm(dW2):.4f}, |db2|={np.linalg.norm(db2):.4f}")

save_candidate("/work/cand_A.npz", np.zeros((128,128)), np.zeros(128), W2_A - fc2_w, b2_A - fc2_b)
save_candidate("/work/cand_B.npz", np.zeros((128,128)), np.zeros(128), W2_B - fc2_w, b2_B - fc2_b)
save_candidate("/work/cand_C.npz", dW1_F1, np.zeros(128), W2_B - fc2_w, b2_B - fc2_b)
save_candidate("/work/cand_D.npz", dW1_F2, np.zeros(128), W2_B - fc2_w, b2_B - fc2_b)
