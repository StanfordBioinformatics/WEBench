# WHY: Measure the group-specific (Cat vs Dog) fine-tune shift in fc2_w, and test unbiasedly (using strictly within-S_cat and within-S_dog contrasts) whether fc1_w was damaged on suppressed-breed neurons.
import numpy as np

fc1_w   = W['fc1_w']
fc1_b   = W['fc1_b']
fc2_w   = W['fc2_w']
fc2_b   = W['fc2_b']
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']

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

d_AS = fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0)
h_AS = d_AS / np.linalg.norm(d_AS)
fc1_ones = fc1_w @ np.ones(128)
h_sig_1 = P_sig @ fc1_ones; h_sig_1 /= np.linalg.norm(h_sig_1)
sig_p1_n = np.linalg.norm(W2_sig - np.outer(W2_sig @ h_sig_1, h_sig_1), axis=1)

A_lin = np.vstack([sig_p1_n[U_all], np.ones(4)]).T
a_as, b_as = np.linalg.lstsq(A_lin, (fc2_w @ h_AS)[U_all], rcond=None)[0]
W2_c3 = fc2_w.copy()
for c in S_all + A_all:
    W2_c3[c] += (a_as * sig_p1_n[c] + b_as - (fc2_w[c] @ h_AS)) * h_AS

# 1. Test group-specific Cat-vs-Dog shift in W2_c3 (and raw fc2_w)!
# Define the 3 group prototype directions in W2_c3 (centered across the 3 groups, and projected perp to h_AS):
m_Gc = W2_c3[G_cat].mean(0)
m_Gd = W2_c3[G_dog].mean(0)
m_U  = W2_c3[U_all].mean(0)
m_all = (m_Gc + m_Gd + m_U) / 3.0

# Group-excess directions (in h-space, orthogonal to h_AS):
def ortho(v, u): return v - (v @ u) * u
g_cat_dir = ortho(m_Gc - m_all, h_AS); g_cat_u = g_cat_dir / np.linalg.norm(g_cat_dir)
g_dog_dir = ortho(m_Gd - m_all, h_AS); g_dog_u = g_dog_dir / np.linalg.norm(g_dog_dir)
g_U_dir   = ortho(m_U  - m_all, h_AS); g_U_u   = g_U_dir   / np.linalg.norm(g_U_dir)
g_cd_dir  = ortho(m_Gc - m_Gd,  h_AS); g_cd_u  = g_cd_dir  / np.linalg.norm(g_cd_dir)

# Orthonormal basis for the 2D group-mean plane span(m_Gc - m_all, m_Gd - m_all):
e1 = g_cd_u  # Cat vs Dog
e2 = ortho(m_U - 0.5*(m_Gc + m_Gd), h_AS); e2 = e2 - (e2 @ e1)*e1; e2 /= np.linalg.norm(e2)  # U vs (Cat+Dog)

print("=== Projections of ALL 12 classes in W2_c3 onto the 2D group plane (e1=Cat-Dog, e2=U-(Cat+Dog)) and onto g_cat_u, g_dog_u ===")
print(" cls |   e1(C-D)  e2(U-CD) |  g_cat_u  g_dog_u   g_U_u | norm_perp_3D")
for c, n in zip(cls_ord, names_ord):
    w = W2_c3[c]
    w_p = w - (w @ h_AS)*h_AS - (w @ e1)*e1 - (w @ e2)*e2
    print(f" {n:>4s} |  {w@e1:+8.4f}  {w@e2:+8.4f} | {w@g_cat_u:+8.4f} {w@g_dog_u:+8.4f} {w@g_U_u:+7.4f} |    {np.linalg.norm(w_p):.4f}")

d9_c3 = W2_c3[9] - W2_c3[S_cat].mean(0)
d3_c3 = W2_c3[3] - W2_c3[S_dog].mean(0)
print(f"\nd9_c3 (9 - m_Sc in C3): norm={np.linalg.norm(d9_c3):.4f}, @e1={d9_c3@e1:+.4f}, @e2={d9_c3@e2:+.4f}, @g_cat_u={d9_c3@g_cat_u:+.4f}, @g_dog_u={d9_c3@g_dog_u:+.4f}")
print(f"d3_c3 (3 - m_Sd in C3): norm={np.linalg.norm(d3_c3):.4f}, @e1={d3_c3@e1:+.4f}, @e2={d3_c3@e2:+.4f}, @g_cat_u={d3_c3@g_cat_u:+.4f}, @g_dog_u={d3_c3@g_dog_u:+.4f}")
print(f"cos(d9_c3 - d3_c3, g_cd_u) = {((d9_c3 - d3_c3) @ g_cd_u) / np.linalg.norm(d9_c3 - d3_c3):+.4f}")
print(f"cos(d9_c3, g_cat_u)        = {(d9_c3 @ g_cat_u) / np.linalg.norm(d9_c3):+.4f}")
print(f"cos(d3_c3, g_dog_u)        = {(d3_c3 @ g_dog_u) / np.linalg.norm(d3_c3):+.4f}")

# 2. Check UNBIASEDLY whether fc1_w was damaged on suppressed-breed neurons!
# Select neurons strictly within S_cat (e.g. 0 vs {5,6}), strictly within S_dog (e.g. 4 vs {8,11}), and strictly within U!
M_c3 = W2_c3 @ fc1_w
mg_cat = M_c3[G_cat].mean(0); mg_cat /= np.linalg.norm(mg_cat)
mg_dog = M_c3[G_dog].mean(0); mg_dog /= np.linalg.norm(mg_dog)
mg_U   = M_c3[U_all].mean(0); mg_U   /= np.linalg.norm(mg_U)
fc1_rn = np.linalg.norm(fc1_w, axis=1)

print("\n=== UNBIASED within-S_cat, within-S_dog, and within-U selective neurons in fc1_w ===")
print(" contrast         | top15: fc1_rn  fc1_b  fc1@1 | al(M[c])  al(M[c]-M[oth])  al(mg_grp) | ||W2_diff||")
pairs = [
    ("0:Bi vs 5,6", 0, [5,6], mg_cat),
    ("5:Pe vs 0,6", 5, [0,6], mg_cat),
    ("6:Ra vs 0,5", 6, [0,5], mg_cat),
    ("4:Ha vs 8,11", 4, [8,11], mg_dog),
    ("8:Sa vs 4,11", 8, [4,11], mg_dog),
    ("11:W vs 4,8", 11, [4,8], mg_dog),
    ("1:Bo vs 2,7,10", 1, [2,7,10], mg_U),
    ("2:BS vs 1,7,10", 2, [1,7,10], mg_U),
    ("7:RB vs 1,2,10", 7, [1,2,10], mg_U),
    ("10:S vs 1,2,7", 10, [1,2,7], mg_U),
]
for label, c, oth, mgrp in pairs:
    v = fc2_w[c] - fc2_w[oth].mean(0)  # raw fc2_w, strictly within suppressed group!
    top = np.argsort(v)[::-1][:15]
    mc = M_c3[c] / np.linalg.norm(M_c3[c])
    md = M_c3[c] - M_c3[oth].mean(0); md /= np.linalg.norm(md)
    al_c = (fc1_w[top] @ mc / fc1_rn[top]).mean()
    al_d = (fc1_w[top] @ md / fc1_rn[top]).mean()
    al_g = (fc1_w[top] @ mgrp / fc1_rn[top]).mean()
    print(f" {label:16s} | {fc1_rn[top].mean():.4f} {fc1_b[top].mean():+6.3f} {fc1_ones[top].mean():+6.2f} |  {al_c:+6.3f}       {al_d:+6.3f}       {al_g:+6.3f}  |   {np.linalg.norm(v):.4f}")

# 3. Also check directly: what is fc1_w projected onto the 3 group-mean directions (mg_cat, mg_dog, mg_U)
#    and correlated across all 128 hidden units with W2_c3[9]-m_Sc, W2_c3[3]-m_Sd, and each breed's within-group contrast?
print("\n=== Correlation across all 128 hidden units of (fc1_w @ mg_cat), (fc1_w @ mg_dog), (fc1_w @ mg_U) with W2_c3 contrasts ===")
f_cat = fc1_w @ mg_cat
f_dog = fc1_w @ mg_dog
f_U   = fc1_w @ mg_U
for label, v in [
    ("W2_c3[9] - m_Sc", d9_c3),
    ("W2_c3[3] - m_Sd", d3_c3),
    ("W2_c3[0] - 5,6", fc2_w[0] - fc2_w[[5,6]].mean(0)),
    ("W2_c3[5] - 0,6", fc2_w[5] - fc2_w[[0,6]].mean(0)),
    ("W2_c3[6] - 0,5", fc2_w[6] - fc2_w[[0,5]].mean(0)),
    ("W2_c3[4] - 8,11", fc2_w[4] - fc2_w[[8,11]].mean(0)),
    ("W2_c3[8] - 4,11", fc2_w[8] - fc2_w[[4,11]].mean(0)),
    ("W2_c3[11]- 4,8", fc2_w[11] - fc2_w[[4,8]].mean(0)),
]:
    print(f"  {label:16s}: corr(fc1@mg_cat)={np.corrcoef(v, f_cat)[0,1]:+.3f}, corr(fc1@mg_dog)={np.corrcoef(v, f_dog)[0,1]:+.3f}, corr(fc1@mg_U)={np.corrcoef(v, f_U)[0,1]:+.3f}")
