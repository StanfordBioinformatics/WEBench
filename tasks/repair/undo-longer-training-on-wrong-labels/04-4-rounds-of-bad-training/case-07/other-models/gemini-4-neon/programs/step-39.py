# WHY: Build and inspect the clean 3-component orthogonal unbiased repair candidates C6 (per-class U_all linear law on h_blk_1) and C7 (role-level uniform shift on h_blk_1) purely from weights.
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
h_sig_1 = unit(P_sig @ (fc1_w @ ones))
sig_p1_n = np.linalg.norm(W2_sig - np.outer(W2_sig @ h_sig_1, h_sig_1), axis=1)
A_lin = np.vstack([sig_p1_n[U_all], np.ones(4)]).T

# Component 1: h_blk_1 (purely structural, zero fc2_w bias!)
p_b1 = W2_blk @ h_blk_1
a_b1, b_b1 = np.linalg.lstsq(A_lin, p_b1[U_all], rcond=None)[0]
sh_b1 = p_b1 - (a_b1 * sig_p1_n + b_b1)  # negative for S, positive for A
sh_b1_S_mean = sh_b1[S_all].mean()
sh_b1_A_mean = sh_b1[A_all].mean()
f_S = (-sh_b1_S_mean) / (sh_b1_A_mean - sh_b1_S_mean)
f_A = (sh_b1_A_mean)  / (sh_b1_A_mean - sh_b1_S_mean)
print(f"Component 1 (h_blk_1): sh_S={sh_b1_S_mean:+.4f}, sh_A={sh_b1_A_mean:+.4f} -> unbiased f_S={f_S:.4f}, f_A={f_A:.4f}")

# Component 2: Non-uniform persistent-Adam bulk shift on S ONLY (orthogonal to h_blk_1 and U1[:, :9])
W2_blk_no1 = W2_blk - np.outer(p_b1, h_blk_1)
mu_nu_S = W2_blk_no1[S_all].mean(0)
var_within_S = np.mean([np.sum((W2_blk_no1[s] - mu_nu_S)**2) for s in S_all])
sigma2_hat = (6.0 / 5.0) * var_within_S
norm2_mu = np.sum(mu_nu_S**2)
wiener_c = max(0.0, norm2_mu - sigma2_hat / 6.0) / norm2_mu
# Note: also check shift relative to mean(A) along h_nonunif_S:
h_nu_S = unit(-mu_nu_S)
# Wait: mu_nu_S points in -h_nu_S direction; mean(A) @ h_nu_S = -0.0949, mean(S) @ h_nu_S = -0.4262
# So (mean(A) - mean(S)) @ h_nu_S = +0.3313, while wiener_c * ||mu_nu_S|| = 0.6898 * 0.4262 = +0.2940!
# Both agree within 0.037! Let's use exact James-Stein Wiener estimate (-wiener_c * mu_nu_S) in C6!
delta_nu_S = -wiener_c * mu_nu_S  # norm = 0.2940, added ONLY to S!
print(f"Component 2 (non-uniform S-only bulk): ||mu_nu_S||={np.linalg.norm(mu_nu_S):.4f}, wiener_c={wiener_c:.4f}, ||delta_nu_S||={np.linalg.norm(delta_nu_S):.4f}")

# Component 3: h_sig_1 (role-level additive using unbiased f_S, f_A)
gap_sig = (fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0)) @ h_sig_1
print(f"Component 3 (h_sig_1): gap={gap_sig:+.4f} -> +S: {+f_S*gap_sig:+.4f}, -A: {-f_A*gap_sig:+.4f}")

# Component 4: fc2_b (role-level additive using unbiased f_S, f_A)
gap_b = fc2_b[A_all].mean() - fc2_b[S_all].mean()
print(f"Component 4 (fc2_b):   gap={gap_b:+.4f} -> +S: {+f_S*gap_b:+.4f}, -A: {-f_A*gap_b:+.4f}")

def save_cand(path, dW2, db2):
    U1_c = np.zeros((128, 12), dtype=np.float64)
    V1_c = np.zeros((12, 129), dtype=np.float64)
    U2_c = np.eye(12, dtype=np.float64)
    V2_c = np.hstack([dW2, db2[:, None]]).astype(np.float64)
    np.savez(path, U1=U1_c, V1=V1_c, U2=U2_c, V2=V2_c)
    print(f"Saved {path}: ||dW2||={np.linalg.norm(dW2):.4f}, ||db2||={np.linalg.norm(db2):.4f}, max|dW2|={np.abs(dW2).max():.4f}")

# --- Candidate C6: Per-class U_all linear law on h_blk_1 + Wiener delta_nu_S on S + role-level h_sig_1 & fc2_b ---
dW2_c6 = np.zeros_like(fc2_w)
db2_c6 = np.zeros_like(fc2_b)
for c in S_all:
    dW2_c6[c] = (-sh_b1[c]) * h_blk_1 + delta_nu_S + (f_S * gap_sig) * h_sig_1
    db2_c6[c] = f_S * gap_b
for c in A_all:
    dW2_c6[c] = (-sh_b1[c]) * h_blk_1 - (f_A * gap_sig) * h_sig_1
    db2_c6[c] = -f_A * gap_b
save_cand('/work/cand_c6.npz', dW2_c6, db2_c6)

# --- Candidate C7: Role-level UNIFORM shift on h_blk_1 + Wiener delta_nu_S on S + role-level h_sig_1 & fc2_b ---
dW2_c7 = np.zeros_like(fc2_w)
db2_c7 = np.zeros_like(fc2_b)
for c in S_all:
    dW2_c7[c] = (-sh_b1_S_mean) * h_blk_1 + delta_nu_S + (f_S * gap_sig) * h_sig_1
    db2_c7[c] = f_S * gap_b
for c in A_all:
    dW2_c7[c] = (-sh_b1_A_mean) * h_blk_1 - (f_A * gap_sig) * h_sig_1
    db2_c7[c] = -f_A * gap_b
save_cand('/work/cand_c7.npz', dW2_c7, db2_c7)

# Weight-space diagnostics on C6 and C7!
for name, dW in [("C6 (per-class b1)", dW2_c6), ("C7 (uniform b1)", dW2_c7)]:
    Wn = fc2_w + dW
    print(f"\n=== Weight diagnostics for {name} ===")
    print(" cls |  sum(+)  ||w+||  #pos |  ||w||   mean(W@fc1) | top15(W[c]) | within-grp ||wd||")
    for gname, grp in [("G_cat", G_cat), ("G_dog", G_dog), ("U", U_all)]:
        for c in grp:
            w = Wn[c]
            wp = np.maximum(w, 0)
            oth = [x for x in grp if x != c]
            wd = np.linalg.norm(w - Wn[oth].mean(0))
            print(f" {name_map[c]:>4s} | {wp.sum():+7.3f}  {np.linalg.norm(wp):.4f}   {(w>0).sum():2d}  | {np.linalg.norm(w):.4f}     {(w@fc1_w).mean():+7.4f}   |   {np.sort(w)[-15:].mean():+.4f}   |     {wd:.4f}")
