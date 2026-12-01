# WHY: Diagnose whether fc1_w and fc1_b suffered systematic suppression/amplification on affected-breed neurons, and inspect the exact healthy balance law and group-specific shifts in fc2_w.
import numpy as np

fc1_w   = W['fc1_w']
fc1_b   = W['fc1_b']
fc2_w   = W['fc2_w']
fc2_b   = W['fc2_b']
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']
attn_q  = W['attn_q']

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]
name_map = dict(zip(cls_ord, names_ord))

U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = U1[:, 9:] @ U1[:, 9:].T
W2_sig = fc2_w @ P_sig
W2_blk = fc2_w @ P_blk

d_AS = fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0)
h_AS = d_AS / np.linalg.norm(d_AS)
fc1_ones = fc1_w @ np.ones(128)
h_sig_1 = P_sig @ fc1_ones; h_sig_1 /= np.linalg.norm(h_sig_1)
sig_p1_n = np.linalg.norm(W2_sig - np.outer(W2_sig @ h_sig_1, h_sig_1), axis=1)

# Build C3 weights (W2_c3) as a clean reference for breed directions
A_lin = np.vstack([sig_p1_n[U_all], np.ones(4)]).T
a_as, b_as = np.linalg.lstsq(A_lin, (fc2_w @ h_AS)[U_all], rcond=None)[0]
W2_c3 = fc2_w.copy()
for c in S_all + A_all:
    W2_c3[c] += (a_as * sig_p1_n[c] + b_as - (fc2_w[c] @ h_AS)) * h_AS

M_c3 = W2_c3 @ fc1_w  # (12, 128) in g-space

# 1. Check for EACH breed c: look at neurons selective for c WITHIN its 4-breed group:
#    score_c[j] = W2_c3[c, j] - mean_{k in grp, k!=c} W2_c3[k, j]
#    (Note: within-group contrast cancels global/group shifts!)
print("=== Within-group breed-selective neurons (top 15 per breed) in fc1_w and fc1_b ===")
print(" cls | fc1_rn  fc1_b  fc1@1  fc1@rb | align(fc1[j], M_c3[c])  align(fc1[j], M_c3[grp_mean]) | top_score")
rb = np.maximum(conv6_b, 0)
fc1_rb = fc1_w @ rb
fc1_rn = np.linalg.norm(fc1_w, axis=1)
for gname, grp in [("G_cat", G_cat), ("G_dog", G_dog), ("U", U_all)]:
    mg = M_c3[grp].mean(0); mg /= np.linalg.norm(mg)
    for c in grp:
        others = [x for x in grp if x != c]
        score = W2_c3[c] - W2_c3[others].mean(0)
        top = np.argsort(score)[::-1][:15]
        mc = M_c3[c] / np.linalg.norm(M_c3[c])
        al_c = (fc1_w[top] @ mc / fc1_rn[top]).mean()
        al_g = (fc1_w[top] @ mg / fc1_rn[top]).mean()
        print(f" {name_map[c]:>4s} | {fc1_rn[top].mean():.4f} {fc1_b[top].mean():+6.3f} {fc1_ones[top].mean():+6.2f} {fc1_rb[top].mean():+6.2f} | "
              f"        {al_c:+6.3f}                    {al_g:+6.3f}          | {score[top].mean():+.4f}")

# 2. Check specifically: for neurons that distinguish (S_cat vs 9) and (S_dog vs 3),
#    check fc1_w[j] projected onto M_c3[G_cat].mean(0) and M_c3[G_dog].mean(0) and ones!
print("\n=== Check fc1_w projection of (9 vs S_cat) and (3 vs S_dog) selective neurons (using W2_c3!) ===")
mg_cat = M_c3[G_cat].mean(0); mg_cat /= np.linalg.norm(mg_cat)
mg_dog = M_c3[G_dog].mean(0); mg_dog /= np.linalg.norm(mg_dog)
mg_U   = M_c3[U_all].mean(0); mg_U   /= np.linalg.norm(mg_U)
ones_u = np.ones(128) / np.sqrt(128)

for label, v in [
    ("W2_c3[9] - m_Sc", W2_c3[9] - W2_c3[S_cat].mean(0)),
    ("W2_c3[3] - m_Sd", W2_c3[3] - W2_c3[S_dog].mean(0)),
    ("W2_c3[0] - m_569", W2_c3[0] - W2_c3[[5,6,9]].mean(0)),
    ("W2_c3[5] - m_069", W2_c3[5] - W2_c3[[0,6,9]].mean(0)),
    ("W2_c3[6] - m_059", W2_c3[6] - W2_c3[[0,5,9]].mean(0)),
    ("W2_c3[4] - m_8113", W2_c3[4] - W2_c3[[8,11,3]].mean(0)),
    ("W2_c3[8] - m_4113", W2_c3[8] - W2_c3[[4,11,3]].mean(0)),
    ("W2_c3[11]- m_483", W2_c3[11] - W2_c3[[4,8,3]].mean(0)),
    ("W2_c3[1] - m_2710", W2_c3[1] - W2_c3[[2,7,10]].mean(0)),
    ("W2_c3[2] - m_1710", W2_c3[2] - W2_c3[[1,7,10]].mean(0)),
    ("W2_c3[7] - m_1210", W2_c3[7] - W2_c3[[1,2,10]].mean(0)),
    ("W2_c3[10]- m_127", W2_c3[10] - W2_c3[[1,2,7]].mean(0)),
]:
    vu = v / np.linalg.norm(v)
    gvec = fc1_w.T @ vu  # mapped back to g-space!
    print(f"  {label:18s}: ||fc1^T v||={np.linalg.norm(gvec):.3f} | gvec@mg_cat={gvec@mg_cat:+.3f} gvec@mg_dog={gvec@mg_dog:+.3f} gvec@mg_U={gvec@mg_U:+.3f} gvec@1={gvec@ones_u:+.3f}")

# 3. Check if fc1_w has ANY suspicious alignment with h_blk (recall h_blk is in U1[:, 9:]!)
Ub, sb, Vtb = np.linalg.svd(W2_blk, full_matrices=False)
h_blk = Vtb[0] if Vtb[0].mean() > 0 else -Vtb[0]
g_hblk = fc1_w.T @ h_blk
print(f"\n||fc1_w^T @ h_blk|| = {np.linalg.norm(g_hblk):.4f} (compare avg bulk s1 ~ 0.65)")
print(f"  g_hblk @ mg_cat = {g_hblk @ mg_cat:+.4f}, @ mg_dog = {g_hblk @ mg_dog:+.4f}, @ mg_U = {g_hblk @ mg_U:+.4f}, @ 1 = {g_hblk @ ones_u:+.4f}")

# 4. Check healthy balance law on U_all: linear in sig_norm vs quadratic in sig_norm^2 vs linear in ||w_perp_hAS||!
# Wait: for each class c, decompose fc2_w[c] into (w_c @ h_AS) * h_AS + w_c_perp!
w_perp_AS = fc2_w - np.outer(fc2_w @ h_AS, h_AS)
norm_perp_AS = np.linalg.norm(w_perp_AS, axis=1)
proj_AS = fc2_w @ h_AS
proj_blk = fc2_w @ h_blk
w_perp_blk = fc2_w - np.outer(proj_blk, h_blk)
norm_perp_blk = np.linalg.norm(w_perp_blk, axis=1)

print("\n=== Healthy balance laws on U_all=[1,2,7,10] (compare linear vs quadratic fit residuals) ===")
for xname, x in [("sig_p1_n", sig_p1_n), ("sig_p1_n^2", sig_p1_n**2), ("norm_perp_AS", norm_perp_AS), ("norm_perp_AS^2", norm_perp_AS**2), ("norm_perp_blk", norm_perp_blk)]:
    for yname, y in [("proj_AS", proj_AS), ("proj_blk", proj_blk)]:
        r = np.corrcoef(x[U_all], y[U_all])[0,1]
        A = np.vstack([x[U_all], np.ones(4)]).T
        coef = np.linalg.lstsq(A, y[U_all], rcond=None)[0]
        pred_U = A @ coef
        rmse = np.sqrt(np.mean((y[U_all] - pred_U)**2))
        print(f"  {yname:8s} vs {xname:14s}: r={r:+.5f}, rmse_U={rmse:.5f}, coef=({coef[0]:+.4f}, {coef[1]:+.4f})")
