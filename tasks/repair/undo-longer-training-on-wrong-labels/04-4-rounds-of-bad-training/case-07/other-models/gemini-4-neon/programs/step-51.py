# WHY: Check norm-balance law sensitivity on U_all, inspect top entries of mu_nu_S (explaining A's -0.095 projection), and analyze the exact shrinkage of 9:Si and 3:GP in P_within and W2_blk.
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
p_b1 = W2_blk @ h_blk_1

m_Gc_s = W2_sig[G_cat].mean(0)
m_Gd_s = W2_sig[G_dog].mean(0)
m_U_s  = W2_sig[U_all].mean(0)
v_U_CD = unit(m_U_s - 0.5*(m_Gc_s + m_Gd_s))
v_C_D  = unit(m_Gc_s - m_Gd_s)
Q_grp, _ = np.linalg.qr(np.column_stack([v_U_CD, v_C_D]))
h_sig_1 = unit(P_sig @ (fc1_w @ ones))
h_sig_perp_UCD = unit((P_sig @ (fc1_w @ ones)) - ((fc1_w @ ones) @ v_U_CD) * v_U_CD)
h_sig_clean = unit((P_sig @ (fc1_w @ ones)) - Q_grp @ (Q_grp.T @ (fc1_w @ ones)))

# 1. Compare norm-balance laws for p_b1 on U_all:
#    Use physically meaningful discriminative norms:
#    - full ||W2_sig[c]||
#    - ||W2_sig perp h_sig_1||
#    - ||W2_sig perp h_sig_clean||
#    - ||W2_sig||^2
#    - ||W2_sig perp h_sig_1||^2
#    - ||W2_perp_b1|| (total norm perp to h_blk_1)
norms_dict = {
    "||W2_sig||":        np.linalg.norm(W2_sig, axis=1),
    "||W2_sig||^2":      np.sum(W2_sig**2, axis=1),
    "||W2_sig_p1||":     np.linalg.norm(W2_sig - np.outer(W2_sig @ h_sig_1, h_sig_1), axis=1),
    "||W2_sig_p1||^2":   np.sum((W2_sig - np.outer(W2_sig @ h_sig_1, h_sig_1))**2, axis=1),
    "||W2_sig_pUCD||":   np.linalg.norm(W2_sig - np.outer(W2_sig @ h_sig_perp_UCD, h_sig_perp_UCD), axis=1),
    "||W2_sig_pUCD||^2": np.sum((W2_sig - np.outer(W2_sig @ h_sig_perp_UCD, h_sig_perp_UCD))**2, axis=1),
    "||W2_sig_pcln||":   np.linalg.norm(W2_sig - np.outer(W2_sig @ h_sig_clean, h_sig_clean), axis=1),
    "||W2_sig_pcln||^2": np.sum((W2_sig - np.outer(W2_sig @ h_sig_clean, h_sig_clean))**2, axis=1),
}
print("=== Healthy balance laws for p_b1 = W2_blk @ h_blk_1 on U_all=[1,2,7,10] ===")
for nname, x in norms_dict.items():
    A = np.vstack([x[U_all], np.ones(4)]).T
    coef = np.linalg.lstsq(A, p_b1[U_all], rcond=None)[0]
    r = np.corrcoef(x[U_all], p_b1[U_all])[0, 1]
    sh = p_b1 - (coef[0] * x + coef[1])
    fS = (-sh[S_all].mean()) / (sh[A_all].mean() - sh[S_all].mean())
    bC = (1-fS)*sh[S_cat].mean() + fS*sh[9]
    bD = (1-fS)*sh[S_dog].mean() + fS*sh[3]
    print(f"  {nname:18s}: r={r:+.5f} rmse={np.sqrt(np.mean(sh[U_all]**2)):.4f} | sh_S={sh[S_all].mean():+.4f} sh_A={sh[A_all].mean():+.4f} f_S={fS:.3f} | bC={bC:+.4f} bD={bD:+.4f}")

# 2. Inspect top 15 entries of mu_nu_S (W2_blk_no1[S].mean(0)) to see WHY A projects at -0.095!
W2_blk_no1 = W2_blk - np.outer(p_b1, h_blk_1)
mu_nu_S = W2_blk_no1[S_all].mean(0)
h_nu_S = unit(-mu_nu_S)
print("\n=== Top 15 hidden units contributing to h_nu_S (orthogonal to h_blk_1 and U1[:, :9]) ===")
print("  j | h_nu_S |  m_S_b1  m_A_b1  m_U_b1 | raw m_S   9:Si   3:GP   m_U | fc1_b  fc1@1")
for j in np.argsort(np.abs(h_nu_S))[::-1][:15]:
    print(f"{j:3d} | {h_nu_S[j]:+6.3f} | {W2_blk_no1[S_all,j].mean():+7.3f} {W2_blk_no1[A_all,j].mean():+7.3f} {W2_blk_no1[U_all,j].mean():+7.3f} | "
          f"{fc2_w[S_all,j].mean():+7.3f} {fc2_w[9,j]:+6.3f} {fc2_w[3,j]:+6.3f} {fc2_w[U_all,j].mean():+6.3f} | {fc1_b[j]:+6.3f} {fc1_w[j].sum():+6.2f}")

# Check what happens to h_nu_S if we look at (m_A_no1 - m_S_no1) vs (m_U_no1 - m_S_no1) vs (-m_S_no1)
# Specifically check: how much of h_nu_S is POSITIVE vs NEGATIVE entries?
print(f"\nh_nu_S stats: min={h_nu_S.min():+.3f} max={h_nu_S.max():+.3f} frac_pos={(h_nu_S>0).mean():.3f}")
# Check dot product of h_nu_S with W2_blk_no1[c] per class!
print("Per-class W2_blk_no1 @ h_nu_S:")
for c, n in zip(cls_ord, names_ord):
    print(f"  {n:>4s}: {W2_blk_no1[c] @ h_nu_S:+.4f}")

# 3. Check W2_blk residual norms AFTER removing BOTH h_blk_1 and delta_nu_S!
#    Check if 9:Si and 3:GP also shrank in W2_blk_no1!
print("\n=== Per-class residual norm in W2_blk orthogonal to span(h_blk_1, h_nu_S) ===")
W2_blk_rem = W2_blk_no1 - np.outer(W2_blk_no1 @ h_nu_S, h_nu_S)
for gname, grp in [("G_cat", G_cat), ("G_dog", G_dog), ("U", U_all)]:
    print(f"{gname}: " + "  ".join(f"{name_map[c]}:{np.linalg.norm(W2_blk_rem[c]):.4f}" for c in grp))
    print("  LOO dist in W2_blk_rem: " + "  ".join(f"{name_map[c]}:{np.linalg.norm(W2_blk_rem[c] - W2_blk_rem[[x for x in grp if x!=c]].mean(0)):.4f}" for c in grp))

# 4. Check: on U_all, what is the healthy ratio of ||W2_sig_pcln[c]|| vs ||W2_blk_rem[c]||?
print("\n=== Ratio of ||W2_sig_pcln|| / ||W2_blk_rem|| across all 12 classes ===")
x_sig = norms_dict["||W2_sig_pcln||"]
for c, n in zip(cls_ord, names_ord):
    rb = np.linalg.norm(W2_blk_rem[c])
    print(f"  {n:>4s}: sig_pcln={x_sig[c]:.4f}  blk_rem={rb:.4f}  ratio={x_sig[c]/rb:.3f}")
