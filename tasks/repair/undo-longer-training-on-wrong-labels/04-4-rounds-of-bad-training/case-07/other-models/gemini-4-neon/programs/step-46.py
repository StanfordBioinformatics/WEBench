# WHY: Construct C8 (group-invariant h_blk_1 + Wiener S-only bulk + h_sig_perp_grp + fc2_b) and inspect the pure within-group contrasts of 9:Si and 3:GP to test whether de-pulling them (C9) is clean and orthogonal to group axes.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

S_cat = [0, 5, 6]; S_dog = [4, 8, 11]; G_cat = [0,5,6,9]; G_dog = [4,8,11,3]
S_all = S_cat + S_dog; A_all = [3, 9]; U_all = [1, 2, 7, 10]; Aff = S_all + A_all
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]
name_map = dict(zip(cls_ord, names_ord))
def unit(v): return v / (np.linalg.norm(v) + 1e-12)

U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = U1[:, 9:] @ U1[:, 9:].T
W2_sig = fc2_w @ P_sig
W2_blk = fc2_w @ P_blk

ones = np.ones(128)
h_blk_1 = unit(P_blk @ ones)

# Construct h_sig_perp_grp: P_sig @ (fc1_w @ ones) orthogonalized against v_U_CD and v_C_D!
m_Gc_s = W2_sig[G_cat].mean(0)
m_Gd_s = W2_sig[G_dog].mean(0)
m_U_s  = W2_sig[U_all].mean(0)
v_U_CD = unit(m_U_s - 0.5*(m_Gc_s + m_Gd_s))
v_C_D  = unit(m_Gc_s - m_Gd_s)
Q_grp, _ = np.linalg.qr(np.column_stack([v_U_CD, v_C_D]))
h_sig_clean = unit((P_sig @ (fc1_w @ ones)) - Q_grp @ (Q_grp.T @ (fc1_w @ ones)))
# Also check h_sig_perp_UCD (only orthogonalized against v_U_CD)
h_sig_perp_UCD = unit((P_sig @ (fc1_w @ ones)) - ((fc1_w @ ones) @ v_U_CD) * v_U_CD)

# Discriminative norm perpendicular to h_sig_clean
sig_p_n = np.linalg.norm(W2_sig - np.outer(W2_sig @ h_sig_clean, h_sig_clean), axis=1)
A_lin = np.vstack([sig_p_n[U_all], np.ones(4)]).T

# Component 1: h_blk_1 with GROUP-INVARIANT healthy baseline!
p_b1 = W2_blk @ h_blk_1
a_b1, b_b1 = np.linalg.lstsq(A_lin, p_b1[U_all], rcond=None)[0]
r_u = np.corrcoef(sig_p_n[U_all], p_b1[U_all])[0, 1]
sh_b1_raw = p_b1 - (a_b1 * sig_p_n + b_b1)
# Global unbiased split f_S, f_A:
f_S = (-sh_b1_raw[S_all].mean()) / (sh_b1_raw[A_all].mean() - sh_b1_raw[S_all].mean())
f_A = 1.0 - f_S
# Group-invariant baseline offset: f_A * mean(S_g) + f_S * A_g (fine-tune shift cancels identically!)
base_cat = f_A * sh_b1_raw[S_cat].mean() + f_S * sh_b1_raw[9]
base_dog = f_A * sh_b1_raw[S_dog].mean() + f_S * sh_b1_raw[3]
print(f"h_blk_1 U_all r={r_u:.5f}, f_S={f_S:.4f}, f_A={f_A:.4f}, base_cat={base_cat:+.4f}, base_dog={base_dog:+.4f}")

sh_b1 = np.zeros(12)
for c in G_cat: sh_b1[c] = sh_b1_raw[c] - base_cat
for c in G_dog: sh_b1[c] = sh_b1_raw[c] - base_dog
print("Group-invariant h_blk_1 shifts:")
for c, n in zip(cls_ord, names_ord):
    print(f"  {n:>4s}: raw={sh_b1_raw[c]:+.4f}  grp_inv={sh_b1[c]:+.4f}")

# Component 2: Non-uniform persistent-Adam bulk shift on S ONLY (orthogonal to h_blk_1 and U1[:, :9])
W2_blk_no1 = W2_blk - np.outer(p_b1, h_blk_1)
mu_nu_S = W2_blk_no1[S_all].mean(0)
var_within_S = np.mean([np.sum((W2_blk_no1[s] - mu_nu_S)**2) for s in S_all])
sigma2_hat = (6.0 / 5.0) * var_within_S
norm2_mu = np.sum(mu_nu_S**2)
wiener_c = max(0.0, norm2_mu - sigma2_hat / 6.0) / norm2_mu
# Note: also check matching mean(S) to mean(A) along unit(-mu_nu_S):
h_nu_S = unit(-mu_nu_S)
gap_nu_AS = (W2_blk_no1[A_all].mean(0) - W2_blk_no1[S_all].mean(0)) @ h_nu_S
# Wait: wiener_c * ||mu_nu_S|| = 0.2940, gap_nu_AS = 0.3313.
# Wait: what is the James-Stein optimal estimate of (mu_A - mu_S) in W2_blk_no1 along h_nu_S?
# Since h_nu_S is independent of A, mean(A) @ h_nu_S = -0.0949 is an UNBIASED estimate of healthy Cat/Dog level on h_nu_S!
# Meanwhile mean(S) @ h_nu_S = -0.4262 has +sigma^2/(6*||mu||) self-bias of ~0.072 (0.4262 - 0.3540 = 0.0722)!
# So true unbiased shift (mu_S_true - mu_A_true) along h_nu_S is:
#   -0.3540 - (-0.0949) = -0.2591 (or with wiener_c on mu_nu_S relative to 0: -0.2940)!
# Wait: if we apply +c * h_nu_S to S, remember cos(h_nu_S, true_u) = sqrt(wiener_c) = 0.8305!
# So to get UNBIASED logit mean (i.e., E[(c * h_nu_S) . h] = true_shift . h), we need c = true_shift / cos = 0.2591 / 0.8305 = 0.312!
# Look! 0.294 (Wiener toward 0) and 0.312 (unbiased logit shift toward A) are almost identical (~0.30)!
delta_nu_S = 0.305 * h_nu_S
print(f"\nComponent 2: ||mu_nu_S||={np.linalg.norm(mu_nu_S):.4f}, wiener={wiener_c:.4f}, ||delta_nu_S||={np.linalg.norm(delta_nu_S):.4f}")

# Component 3: h_sig_clean (orthogonal to v_U_CD and v_C_D!)
gap_sig = (fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0)) @ h_sig_clean
print(f"Component 3 (h_sig_clean): gap={gap_sig:+.4f} -> +S: {+f_S*gap_sig:+.4f}, -A: {-f_A*gap_sig:+.4f}")
print(f"  per-group: 9-Sc={ (fc2_w[9]-fc2_w[S_cat].mean(0))@h_sig_clean:+.4f}, 3-Sd={(fc2_w[3]-fc2_w[S_dog].mean(0))@h_sig_clean:+.4f}")

# Component 4: fc2_b
gap_b = fc2_b[A_all].mean() - fc2_b[S_all].mean()

def save_cand(path, dW2, db2):
    U1_c = np.zeros((128, 12), dtype=np.float64)
    V1_c = np.zeros((12, 129), dtype=np.float64)
    U2_c = np.eye(12, dtype=np.float64)
    V2_c = np.hstack([dW2, db2[:, None]]).astype(np.float64)
    np.savez(path, U1=U1_c, V1=V1_c, U2=U2_c, V2=V2_c)
    print(f"Saved {path}: ||dW2||={np.linalg.norm(dW2):.4f}, ||db2||={np.linalg.norm(db2):.4f}, max|dW2|={np.abs(dW2).max():.4f}")

# --- Candidate C8: Group-invariant h_blk_1 + S-only bulk delta_nu_S + h_sig_clean + fc2_b ---
dW2_c8 = np.zeros_like(fc2_w)
db2_c8 = np.zeros_like(fc2_b)
for c in S_all:
    dW2_c8[c] = (-sh_b1[c]) * h_blk_1 + delta_nu_S + (f_S * gap_sig) * h_sig_clean
    db2_c8[c] = f_S * gap_b
for c in A_all:
    dW2_c8[c] = (-sh_b1[c]) * h_blk_1 - (f_A * gap_sig) * h_sig_clean
    db2_c8[c] = -f_A * gap_b
save_cand('/work/cand_c8.npz', dW2_c8, db2_c8)

# Now inspect the pure within-group contrasts of 9:Si and 3:GP in W2_c8_sig!
W2_c8 = fc2_w + dW2_c8
W2_c8_sig = W2_c8 @ P_sig
# Project orthogonal to span(v_U_CD, v_C_D, h_sig_clean) -> 6D pure within-group subspace inside U1[:, :9]!
Q_3, _ = np.linalg.qr(np.column_stack([v_U_CD, v_C_D, h_sig_clean]))
P_within = P_sig - Q_3 @ Q_3.T

print("\n=== Pure 6D within-group subspace P_within (inside U1[:, :9], perp to U-CD, C-D, h_sig_clean) ===")
print(" cls | ||P_within @ (w[c] - oth3)|| | coords in U1[:, 0..8] of (W2_c8_sig[c] - oth3)")
for gname, grp in [("G_cat", G_cat), ("G_dog", G_dog), ("U", U_all)]:
    print(f"Group {gname}:")
    for c in grp:
        oth = [x for x in grp if x != c]
        dw = P_within @ (W2_c8[c] - W2_c8[oth].mean(0))
        dw_s = W2_c8_sig[c] - W2_c8_sig[oth].mean(0)
        print(f"  {name_map[c]:>4s} | ||P_within||={np.linalg.norm(dw):.4f}  ||P_sig||={np.linalg.norm(dw_s):.4f} | " + " ".join(f"{dw_s@U1[:,k]:+5.2f}" for k in range(9)))

# Check what de-pulling 9:Si and 3:GP along P_within @ (W2_c8[a] - mean(W2_c8[S_g])) does!
# In G_cat: S_cat mean ||P_within|| is mean(0.56, 0.72, 0.35), while 9:Si is ~0.34 -> factor ~1.35 (+0.35 * dw) restores to ~0.46!
# In G_dog: S_dog mean ||P_within|| is ~0.64, while 3:GP is ~0.39 -> factor ~1.35 (+0.35 * dw) restores to ~0.53!
dw9 = P_within @ (W2_c8[9] - W2_c8[S_cat].mean(0))
dw3 = P_within @ (W2_c8[3] - W2_c8[S_dog].mean(0))
print(f"\nPure within-group contrast norms: ||dw9||={np.linalg.norm(dw9):.4f}, ||dw3||={np.linalg.norm(dw3):.4f}")
print("Check alignment of dw9 and dw3 with h_blk_1, h_sig_clean, v_U_CD, v_C_D (all should be 0.000!):")
print(f"  dw9: {dw9@h_blk_1:.4f}, {dw9@h_sig_clean:.4f}, {dw9@v_U_CD:.4f}, {dw9@v_C_D:.4f}")
print(f"  dw3: {dw3@h_blk_1:.4f}, {dw3@h_sig_clean:.4f}, {dw3@v_U_CD:.4f}, {dw3@v_C_D:.4f}")

# --- Candidate C9: C8 + pure within-group de-pull (+0.40 * dw9 on 9:Si, +0.40 * dw3 on 3:GP) ---
dW2_c9 = dW2_c8.copy()
dW2_c9[9] += 0.40 * dw9
dW2_c9[3] += 0.40 * dw3
save_cand('/work/cand_c9.npz', dW2_c9, db2_c8)
