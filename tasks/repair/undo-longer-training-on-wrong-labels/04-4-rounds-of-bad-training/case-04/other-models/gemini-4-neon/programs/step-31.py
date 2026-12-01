# WHY: Check in/out decomposition of W2_A, construct refined fc2 repair (cand_E) and fully-protected fc1+fc2 repairs (cand_F, cand_G) using existing fc1_w output directions u_f1 orthogonalized against unaffected and DC subspaces.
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
U_sorted = np.mean([np.sort(fc2_w[u]) for u in U_idx], axis=0)

# Build h_hyb (r=0.8) and check its in/out decomposition on W2_A
mu08 = 0.8 * f1_ones + fc1_b
z08 = mu08 / f1_s
eh08 = mu08 * norm.cdf(z08) + f1_s * norm.pdf(z08); eh08 /= np.linalg.norm(eh08)
eh08_in = P12 @ eh08; eh08_out = eh08 - eh08_in
uo, so, vto = np.linalg.svd(fc2_out[SUP], full_matrices=False)
d0 = -vto[0] if (fc2_out[SUP] @ vto[0]).mean() > 0 else vto[0]

# Compare r=0.8 natural in/out (0.597/0.802) vs empirical g0 in/out (0.535/0.845)
h_hyb = np.linalg.norm(eh08_out) * d0 + eh08_in; h_hyb /= np.linalg.norm(h_hyb)

us_s, ss_s, vts_s = np.linalg.svd(fc2_w[SUP], full_matrices=False)
g0 = -vts_s[0] if vts_s[0].mean() < 0 else vts_s[0]
g0_in_n = np.linalg.norm(P12 @ g0)   # 0.5352
g0_out_n = np.linalg.norm(g0 - P12 @ g0) # 0.8448
h_hyb_emp = g0_out_n * d0 + g0_in_n * (eh08_in / np.linalg.norm(eh08_in))
h_hyb_emp /= np.linalg.norm(h_hyb_emp)

print("=== 1. Compare h_hyb (analytic in/out 0.597/0.802) vs h_hyb_emp (empirical in/out 0.535/0.845) ===")
for name, hv in [("h_hyb (0.597/0.802)", h_hyb), ("h_hyb_emp (0.535/0.845)", h_hyb_emp)]:
    ph = fc2_w @ hv; up = ph[U_idx].mean()
    Wtmp = fc2_w.copy()
    for s in SUP:
        Wtmp[s] = fc2_w[s] - (ph[s] - up) * hv
    # Check p_d0, p_in, mean_w of U vs SUP after alignment!
    Wtmp_out = Wtmp - Wtmp @ P12
    pd0_U = (Wtmp_out[U_idx] @ d0).mean()
    pd0_S = (Wtmp_out[SUP] @ d0).mean()
    pin_U = (Wtmp[U_idx] @ (P12 @ hv)).mean()
    pin_S = (Wtmp[SUP] @ (P12 @ hv)).mean()
    print(f"  {name:24s}: U(p_d0={pd0_U:+.4f}, p_in={pin_U:+.4f}, mean={Wtmp[U_idx].mean():+.4f}) vs "
          f"S(p_d0={pd0_S:+.4f}, p_in={pin_S:+.4f}, mean={Wtmp[SUP].mean():+.4f}), cos(hv,g0)={np.dot(hv,g0):+.4f}")

# Notice! Check why mean(S) was -0.0048 vs mean(U) = -0.0105!
# Let's check exact per-class p_d0 and p_in under h_hyb_emp:
ph_e = fc2_w @ h_hyb_emp; up_e = ph_e[U_idx].mean()
print("\nPer-class p_d0 and p_in AFTER aligning to h_hyb_emp (and un-stretching 2S to 1.00):")
W2_E = fc2_w.copy()
for s in SUP:
    W2_E[s] = fc2_w[s] - (ph_e[s] - up_e) * h_hyb_emp

# Gentle un-stretching of any SUP row with norm > 1.02 (only 2S: 1.22 -> 1.00, keeping proj onto h_hyb_emp exact!)
for s in SUP:
    nw = np.linalg.norm(W2_E[s])
    if nw > 1.02:
        ps = np.dot(W2_E[s], h_hyb_emp)
        w_orth = W2_E[s] - ps * h_hyb_emp
        sc = np.sqrt(1.00**2 - ps**2) / np.linalg.norm(w_orth)
        print(f"  Un-stretching {s}S: |w| {nw:.4f} -> 1.0000 (scale={sc:.4f})")
        W2_E[s] = ps * h_hyb_emp + sc * w_orth

# Compute sparse analytic class moments h_bar from W2_E (before target edit, or with initial target aligned)
W_for_mom = W2_E.copy()
for T_cls in TGT:
    W_for_mom[T_cls] = fc2_w[T_cls] - (ph_e[T_cls] - up_e) * h_hyb_emp
P_mom = W_for_mom @ fc1_w
h_bar = np.zeros((12, 128))
s_eff = 0.5 * f1_s
for b in range(12):
    g_dir = P_mom[b] / np.linalg.norm(P_mom[b])
    mu_b = 0.5 * f1_ones + 4.0 * (fc1_w @ g_dir) + fc1_b
    z_b = mu_b / s_eff
    h_bar[b] = mu_b * norm.cdf(z_b) + s_eff * norm.pdf(z_b)
hs = h_bar / h_bar.mean()

# Target repair for 3T and 6T (gamma=2.5, matching h_hyb_emp projection to U mean up_e)
for T_cls, sups in [(3, G1_sup), (6, G2_sup)]:
    v = hs[sups].mean(axis=0) / (1.0 + 2.5 * hs[T_cls]); v /= np.linalg.norm(v)
    a = (np.dot(fc2_w[T_cls], h_hyb_emp) - up_e) / np.dot(v, h_hyb_emp)
    W2_E[T_cls] = fc2_w[T_cls] - a * v
    print(f"  Target {T_cls}T: a={a:.4f}, |w|={np.linalg.norm(W2_E[T_cls]):.4f}, mean={W2_E[T_cls].mean():+.4f}, "
          f"p05={np.percentile(W2_E[T_cls],5):+.3f}, p95={np.percentile(W2_E[T_cls],95):+.3f}")

b2_E = fc2_b.copy()
b2_shift_sup = fc2_b[U_idx].mean() - fc2_b[SUP].mean()
for s in SUP:
    b2_E[s] = fc2_b[s] + b2_shift_sup

print("\nFull W2_E summary across all 12 classes:")
print("cls    |w|   |in12| |out12|  mean    p05     p50     p95   |  sl   p_d0    p_h")
W2_E_out = W2_E - W2_E @ P12
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    w = W2_E[c]; win = w @ P12; wout = w - win
    q05, q50, q95 = np.percentile(w, [5, 50, 95])
    sl = np.polyfit(U_sorted, np.sort(w), 1)[0]
    print(f"{c:2d}{tag}   {np.linalg.norm(w):5.3f}  {np.linalg.norm(win):5.3f}  {np.linalg.norm(wout):5.3f} "
          f"{w.mean():+7.4f} {q05:+6.3f}  {q50:+6.3f}  {q95:+6.3f}  | {sl:4.2f} {np.dot(wout,d0):+6.3f} {np.dot(w,h_hyb_emp):+6.3f}")

print("\n=== 2. Build Fully-Protected Rank-6 fc1_w Singular-Value Restoration (cand_F full, cand_G half) ===")
# Protect BOTH unaffected breeds AND DC mean directions!
# g-space protected: span(P_E[U_idx], ones, c6bp) -> 6D
# h-space protected: span(fc2_w[U_idx], h_hyb_emp, ones) -> 6D
P_E = W2_E @ fc1_w
Q_gProt, _ = np.linalg.qr(np.column_stack([P_E[U_idx].T, ones, c6bp]))         # (128, 6)
Q_hProt, _ = np.linalg.qr(np.column_stack([fc2_w[U_idx].T, h_hyb_emp, ones]))  # (128, 6)

# Use the EXISTING fc1_w output direction u_f1 = (fc1_w @ g_hat) / ||fc1_w @ g_hat||!
# That directly un-shrinks fc1_w's own singular value along the 6 attenuated within-group directions!
target_g_ratio = 1.28 # unaffected mean |fc1 @ g| / |C6^T @ g| is 1.307 (range 1.237 - 1.418)
U_f = []
V_f = []
for gname, idxs in [("G1", [2, 3, 8, 10]), ("G2", [5, 6, 9, 11])]:
    Wg = W2_E[idxs] - W2_E[idxs].mean(axis=0, keepdims=True)
    uw, sw, vtw = np.linalg.svd(Wg, full_matrices=False)
    for k in range(3):
        uh = vtw[k]
        vg = fc1_w.T @ uh
        g_hat = vg / np.linalg.norm(vg)
        fg = fc1_w @ g_hat
        n_fg = np.linalg.norm(fg)
        u_f1 = fg / n_fg
        n_c6 = np.linalg.norm(C6.T @ g_hat)
        # Orthogonalize u_f1 against Q_hProt, and g_hat against Q_gProt
        u_o = u_f1 - Q_hProt @ (Q_hProt.T @ u_f1); u_on = np.linalg.norm(u_o); u_o /= u_on
        g_o = g_hat - Q_gProt @ (Q_gProt.T @ g_hat); g_on = np.linalg.norm(g_o); g_o /= g_on
        raw_boost = max(0.0, target_g_ratio * n_c6 - n_fg)
        # Boost along (u_o, g_o); cap to keep edit clean and moderate
        boost = min(raw_boost / max(0.75, u_on * g_on), 0.55)
        print(f"  {gname} mode {k}: |fc1 g|={n_fg:.3f}, |C6^T g|={n_c6:.3f}, ratio={n_fg/n_c6:.3f} -> raw={raw_boost:.3f}, u_on={u_on:.3f}, g_on={g_on:.3f}, boost={boost:.3f}")
        U_f.append(boost * u_o)
        V_f.append(g_o)

dW1_F = sum(np.outer(u, v) for u, v in zip(U_f, V_f))
dW1_G = 0.5 * dW1_F
print(f"\ndW1_F: |dW1_F|_F={np.linalg.norm(dW1_F):.4f}, max|entry|={np.abs(dW1_F).max():.4f}, SVs={np.round(np.linalg.svd(dW1_F, compute_uv=False)[:6], 3)}")
print(f"Check |dW1_F @ ones| = {np.linalg.norm(dW1_F @ ones):.2e}, |dW1_F @ c6bp| = {np.linalg.norm(dW1_F @ c6bp):.2e}, |ones^T @ dW1_F| = {np.linalg.norm(ones @ dW1_F):.2e}")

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

eval_both_ratios(fc1_w, W2_E, "Original fc1_w")
eval_both_ratios(fc1_w + dW1_G, W2_E, "fc1_w + dW1_G (0.5x protected u_f1)")
eval_both_ratios(fc1_w + dW1_F, W2_E, "fc1_w + dW1_F (1.0x protected u_f1)")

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

save_candidate("/work/cand_E.npz", np.zeros((128,128)), np.zeros(128), W2_E - fc2_w, b2_E - fc2_b)
save_candidate("/work/cand_F.npz", dW1_F, np.zeros(128), W2_E - fc2_w, b2_E - fc2_b)
save_candidate("/work/cand_G.npz", dW1_G, np.zeros(128), W2_E - fc2_w, b2_E - fc2_b)
