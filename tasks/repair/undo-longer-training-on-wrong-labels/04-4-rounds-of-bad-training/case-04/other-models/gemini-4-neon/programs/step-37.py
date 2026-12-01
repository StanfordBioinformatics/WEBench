# WHY: Construct three final weight-derived candidates (cand_H fc2-only, cand_I calibrated protected fc1+fc2, cand_J conservative 0.6x fc1+fc2) using the exact Cat/Dog-balanced h_bal decomposition, and verify all weight-space metrics.
import numpy as np
from scipy.stats import norm

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
M = W['mislabel_matrix']
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']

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
c6bp = np.maximum(conv6_b, 0); c6bp /= np.linalg.norm(c6bp)
f1_ones = fc1_w @ ones
f1_s = np.linalg.norm(fc1_w, axis=1)
fc2_out = fc2_w - fc2_w @ P12
fc2_in = fc2_w @ P12
U_sorted = np.mean([np.sort(fc2_w[u]) for u in U_idx], axis=0)

# 1. Exact Cat/Dog-balanced suppression direction h_bal
uo, so, vto = np.linalg.svd(fc2_out[SUP], full_matrices=False)
d0 = -vto[0] if (fc2_out[SUP] @ vto[0]).mean() > 0 else vto[0]

mu08 = 0.8 * f1_ones + fc1_b
z08 = mu08 / f1_s
eh08 = mu08 * norm.cdf(z08) + f1_s * norm.pdf(z08); eh08 /= np.linalg.norm(eh08)
eh_in_u = P12 @ eh08; eh_in_u /= np.linalg.norm(eh_in_u)

d_out_SU = (fc2_out[SUP] @ d0).mean() - (fc2_out[U_idx] @ d0).mean()
d_in_SU  = (fc2_in[SUP] @ eh_in_u).mean() - (fc2_in[U_idx] @ eh_in_u).mean()
w_in = abs(d_in_SU) / np.hypot(d_in_SU, d_out_SU)
w_out = abs(d_out_SU) / np.hypot(d_in_SU, d_out_SU)
h_bal = w_out * d0 + w_in * eh_in_u
h_bal /= np.linalg.norm(h_bal)

# Also build target-specific baseline h_tgt using (TGT - U) or (SUP - TGT) ratio?
# Check! For SUP, Delta_s had (in=0.391, out=0.921). For TGT, v_T = h_sups / (1 + 2.5*h_self) ALREADY has its own natural in/out ratio!
# Let's check what v_T's natural in/out ratio is AND how calibrating a_T on h_bal vs on eh08 behaves!
ph_b = fc2_w @ h_bal; up_b = ph_b[U_idx].mean()

W2_H = fc2_w.copy()
for s in SUP:
    W2_H[s] = fc2_w[s] - (ph_b[s] - up_b) * h_bal

# Gentle un-stretch of any SUP row with norm > 1.02 (only 2S: 1.217 -> 1.000, preserving proj onto h_bal)
for s in SUP:
    nw = np.linalg.norm(W2_H[s])
    if nw > 1.02:
        ps = np.dot(W2_H[s], h_bal)
        w_orth = W2_H[s] - ps * h_bal
        sc = np.sqrt(1.00**2 - ps**2) / np.linalg.norm(w_orth)
        print(f"Un-stretching {s}S: |w| {nw:.4f} -> 1.0000 (scale={sc:.4f})")
        W2_H[s] = ps * h_bal + sc * w_orth

# Compute sparse analytic class moments h_bar[b, j]
W_mom = W2_H.copy()
for T_cls in TGT:
    W_mom[T_cls] = fc2_w[T_cls] - (ph_b[T_cls] - up_b) * h_bal
P_mom = W_mom @ fc1_w
h_bar = np.zeros((12, 128))
s_eff = 0.5 * f1_s
for b in range(12):
    g_dir = P_mom[b] / np.linalg.norm(P_mom[b])
    mu_b = 0.5 * f1_ones + 4.0 * (fc1_w @ g_dir) + fc1_b
    z_b = mu_b / s_eff
    h_bar[b] = mu_b * norm.cdf(z_b) + s_eff * norm.pdf(z_b)
hs = h_bar / h_bar.mean()

# Check Target 3T and 6T calibration on h_bal vs eh08!
ph_eh = fc2_w @ eh08; up_eh = ph_eh[U_idx].mean()
print("\n=== 1. Check Target 3T and 6T calibration (v_T = h_sups / (1 + 2.5*h_self)) ===")
for T_cls, sups in [(3, G1_sup), (6, G2_sup)]:
    v = hs[sups].mean(axis=0) / (1.0 + 2.5 * hs[T_cls]); v /= np.linalg.norm(v)
    a_bal = (np.dot(fc2_w[T_cls], h_bal) - up_b) / np.dot(v, h_bal)
    a_eh  = (np.dot(fc2_w[T_cls], eh08) - up_eh) / np.dot(v, eh08)
    print(f"  Target {T_cls}T: |v_in|={np.linalg.norm(P12@v):.3f}, |v_out|={np.linalg.norm(v-P12@v):.3f} | a_bal={a_bal:.4f}, a_eh={a_eh:.4f}")
    # Check both a_bal and average (a_bal + a_eh)/2!
    for lbl, a in [("a_bal", a_bal), ("a_eh ", a_eh), ("avg  ", 0.5*(a_bal+a_eh))]:
        wt = fc2_w[T_cls] - a * v
        print(f"    {lbl} (a={a:.3f}): |wt|={np.linalg.norm(wt):.3f}, mean={wt.mean():+.4f}, p05={np.percentile(wt,5):+.3f}, p95={np.percentile(wt,95):+.3f}, "
              f"p_d0={np.dot(wt-wt@P12, d0):+.3f}, p_in={np.dot(wt@P12, eh_in_u):+.3f}")
    # Use a_bal (consistent with SUP baseline on the exact same vector h_bal!)
    W2_H[T_cls] = fc2_w[T_cls] - a_bal * v

b2_H = fc2_b.copy()
b2_shift_sup = fc2_b[U_idx].mean() - fc2_b[SUP].mean()
for s in SUP:
    b2_H[s] = fc2_b[s] + b2_shift_sup

print("\n=== 2. Full W2_H summary ===")
print("cls    |w|   |in12| |out12|  mean    p05     p50     p95   |  sl   p_d0    p_in")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    w = W2_H[c]; win = w @ P12; wout = w - win
    q05, q50, q95 = np.percentile(w, [5, 50, 95])
    sl = np.polyfit(U_sorted, np.sort(w), 1)[0]
    print(f"{c:2d}{tag}   {np.linalg.norm(w):5.3f}  {np.linalg.norm(win):5.3f}  {np.linalg.norm(wout):5.3f} "
          f"{w.mean():+7.4f} {q05:+6.3f}  {q50:+6.3f}  {q95:+6.3f}  | {sl:4.2f} {np.dot(wout,d0):+6.3f} {np.dot(win,eh_in_u):+6.3f}")

# 3. Cleanly calibrated protected Rank-6 fc1_w restoration (without overshoot on G2 sup-tgt!)
print("\n=== 3. Cleanly calibrated Protected Rank-6 fc1_w restoration (cand_I = 1.0x, cand_J = 0.6x) ===")
P_H = W2_H @ fc1_w
Q_gProt, _ = np.linalg.qr(np.column_stack([P_H[U_idx].T, ones, c6bp]))     # (128, 6)
Q_hProt, _ = np.linalg.qr(np.column_stack([fc2_w[U_idx].T, h_bal, ones]))  # (128, 6)

# Extract the 6 within-group contrast directions g_k (3 in G1, 3 in G2), orthogonalize g_k against Q_gProt,
# then orthonormalize the 6 g-directions into a clean 6D basis Q_aff_g (128 x 6) so the 6 modes NEVER double-count each other!!
G_raw_list = []
for idxs in [[2, 3, 8, 10], [5, 6, 9, 11]]:
    Wg = W2_H[idxs] - W2_H[idxs].mean(axis=0, keepdims=True)
    _, _, vtw = np.linalg.svd(Wg, full_matrices=False)
    for k in range(3):
        vg = fc1_w.T @ vtw[k]
        g_hat = vg / np.linalg.norm(vg)
        g_o = g_hat - Q_gProt @ (Q_gProt.T @ g_hat)
        G_raw_list.append(g_o / np.linalg.norm(g_o))

# Orthonormal 6D basis in g-space spanning the protected affected within-group contrasts!
Q_aff_g, _ = np.linalg.qr(np.column_stack(G_raw_list)) # (128, 6)
# Diagonalize (fc1_w @ Q_aff_g) relative to (C6.T @ Q_aff_g) inside this exact 6D subspace!
# Generalized eigenproblem in 6D: A6 x = lam B6 x where A6 = Q^T fc1^T fc1 Q, B6 = Q^T C6 C6^T Q
A6 = Q_aff_g.T @ (fc1_w.T @ fc1_w) @ Q_aff_g
B6 = Q_aff_g.T @ (C6 @ C6.T) @ Q_aff_g
# Symmetric B6^{-1/2} A6 B6^{-1/2}
evalB, evecB = np.linalg.eigh(B6)
B6_inv_sqrt = evecB @ np.diag(1.0 / np.sqrt(evalB)) @ evecB.T
M6 = B6_inv_sqrt @ A6 @ B6_inv_sqrt
lam6, x6 = np.linalg.eigh(M6)
# Actually, simpler & even cleaner: SVD of fc1_w @ Q_aff_g -> 6 orthogonal input directions g_m and 6 orthogonal output directions u_m!
# Wait: compare each singular direction g_m's gain ||fc1_w @ g_m|| against ||C6.T @ g_m||!
U6, S6, Vt6 = np.linalg.svd(fc1_w @ Q_aff_g, full_matrices=False) # U6: (128,6), S6: (6,), Vt6: (6,6)
G6 = Q_aff_g @ Vt6.T # (128, 6) ORTHONORMAL input directions in g-space, ALL orthogonal to Q_gProt!

target_g_ratio = 1.25 # conservative target below unaffected mean 1.307 (no overshoot!)
U_I_list = []
V_I_list = []
print("Exact orthonormal 6D SVD of fc1_w restricted to Q_aff_g (zero double-counting!):")
for m in range(6):
    gm = G6[:, m]     # unit vector, orthonormal across m=0..5, orthogonal to Q_gProt!
    um = U6[:, m]     # exact existing unit output vector of fc1_w @ gm!
    n_fg = S6[m]      # exact ||fc1_w @ gm||!
    n_c6 = np.linalg.norm(C6.T @ gm)
    um_o = um - Q_hProt @ (Q_hProt.T @ um)
    um_on = np.linalg.norm(um_o); um_o /= um_on
    # Exact boost to bring ||(fc1_w + dW1) @ gm|| up to target_g_ratio * n_c6 (since gm are orthonormal, modes don't interfere!)
    raw_boost = max(0.0, target_g_ratio * n_c6 - n_fg)
    # Cap boost mildly so we never over-boost a low-signal direction
    boost = min(raw_boost, 0.50)
    print(f"  mode {m}: |fc1 gm|={n_fg:.3f}, |C6^T gm|={n_c6:.3f}, ratio={n_fg/n_c6:.3f} -> boost={boost:.3f} (um_orth={um_on:.3f})")
    U_I_list.append(boost * um_o)
    V_I_list.append(gm)

dW1_I = sum(np.outer(u, v) for u, v in zip(U_I_list, V_I_list))
dW1_J = 0.6 * dW1_I
print(f"\ndW1_I: |dW1_I|_F={np.linalg.norm(dW1_I):.4f}, max|entry|={np.abs(dW1_I).max():.4f}, SVs={np.round(np.linalg.svd(dW1_I, compute_uv=False)[:6], 3)}")
print(f"dW1_J: |dW1_J|_F={np.linalg.norm(dW1_J):.4f}, max|entry|={np.abs(dW1_J).max():.4f}")

def eval_both_ratios(W1_new, W2_ref, label):
    print(f"\n  Ratios for {label}:")
    for lname, pairs in [
        ("Unaffected", [(0,1),(0,4),(0,7),(1,4),(1,7),(4,7)]),
        ("G1 sup-tgt", [(2,3),(8,3),(10,3)]),
        ("G1 sup-sup", [(2,8),(2,10),(8,10)]),
        ("G2 sup-tgt", [(5,6),(9,6),(11,6)]),
        ("G2 sup-sup", [(5,9),(5,11),(9,11)]),
    ]:
        rg, ru = [], []
        for a, b in pairs:
            dw = W2_ref[a] - W2_ref[b]; u = dw / np.linalg.norm(dw)
            v = W1_new.T @ u; g = v / np.linalg.norm(v)
            fg = W1_new @ g; nc6 = np.linalg.norm(C6.T @ g)
            rg.append(np.linalg.norm(fg) / nc6)
            ru.append(np.linalg.norm(v) / nc6)
        print(f"    {lname:10s}: |fc1 g|/|C6 g|={np.mean(rg):.3f} {np.round(rg,2)} | |fc1^T u|/|C6 g|={np.mean(ru):.3f} {np.round(ru,2)}")

eval_both_ratios(fc1_w, W2_H, "Original fc1_w")
eval_both_ratios(fc1_w + dW1_J, W2_H, "fc1_w + dW1_J (0.6x orthonormal 6D)")
eval_both_ratios(fc1_w + dW1_I, W2_H, "fc1_w + dW1_I (1.0x orthonormal 6D)")

def save_candidate(path, dW1, db1, dW2, db2):
    dM1 = np.hstack([dW1, db1[:, None]])
    if np.linalg.norm(dM1) == 0:
        U1_out = np.zeros((128, 12), dtype=np.float64)
        V1_out = np.zeros((12, 129), dtype=np.float64)
    else:
        u, s, vt = np.linalg.svd(dM1, full_matrices=False)
        U1_out = (u[:, :12] * s[:12][None, :]).astype(np.float64)
        V1_out = vt[:12, :].astype(np.float64)
        assert np.max(np.abs(dM1 - U1_out @ V1_out)) < 1e-12
    dM2 = np.hstack([dW2, db2[:, None]])
    np.savez(path, U1=U1_out, V1=V1_out, U2=np.eye(12, dtype=np.float64), V2=dM2.astype(np.float64))
    print(f"Saved {path}")

save_candidate("/work/cand_H.npz", np.zeros((128,128)), np.zeros(128), W2_H - fc2_w, b2_H - fc2_b)
save_candidate("/work/cand_I.npz", dW1_I, np.zeros(128), W2_H - fc2_w, b2_H - fc2_b)
save_candidate("/work/cand_J.npz", dW1_J, np.zeros(128), W2_H - fc2_w, b2_H - fc2_b)
