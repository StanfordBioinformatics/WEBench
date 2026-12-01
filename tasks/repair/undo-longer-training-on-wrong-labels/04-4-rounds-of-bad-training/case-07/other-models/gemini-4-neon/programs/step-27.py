# WHY: Check via strictly linear weight-matrix projections whether fc1_w or fc1_b shows systematic directional/asymmetric damage on suppressed vs absorbing vs unaffected breeds, and inspect the exact structure of W2_c3 residuals.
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

M_c3 = W2_c3 @ fc1_w
fc1_rn = np.linalg.norm(fc1_w, axis=1)

# 1. For each breed c, compute unit g-direction mc = M_c3[c] / ||M_c3[c]||
#    Check the linear alignment z = fc1_w @ mc across all 128 hidden units:
#    - How many units have z > 0 vs z < 0?
#    - Mean of top-15 z vs bottom-15 z (symmetry check!)
#    - Correlation of z with W2_c3[c] (positive half vs negative half!)
print("=== Linear alignment z_c = fc1_w @ (M_c3[c]/||M_c3[c]||) across all 128 hidden units ===")
print(" cls |  ||z_c||  mean(z) #z>0 | top15(z) bot15(z) | corr(z, W2_c3[c]) | on top15(W2_c3[c]): mean(z) mean(b1) mean(fc1@1)")
for c, n in zip(cls_ord, names_ord):
    mc = M_c3[c] / np.linalg.norm(M_c3[c])
    z = fc1_w @ mc
    top_z = np.sort(z)[-15:].mean()
    bot_z = np.sort(z)[:15].mean()
    corr_zw = np.corrcoef(z, W2_c3[c])[0, 1]
    top_w = np.argsort(W2_c3[c])[::-1][:15]
    print(f" {n:>4s} |  {np.linalg.norm(z):.4f}  {z.mean():+7.4f}  {(z>0).sum():3d} |  {top_z:+7.4f}  {bot_z:+7.4f} |      {corr_zw:+7.4f}      |      {z[top_w].mean():+7.4f}   {fc1_b[top_w].mean():+6.3f}    {fc1_ones[top_w].mean():+6.2f}")

# 2. Check specifically why 4:Ha, 8:Sa, 11:W had negative al(mg_dog) earlier!
#    Compare top15(W2_c3[c]) vs top15(W2_c3[c] - W2_c3[oth]) for G_dog and G_cat!
mg_cat = M_c3[G_cat].mean(0); mg_cat /= np.linalg.norm(mg_cat)
mg_dog = M_c3[G_dog].mean(0); mg_dog /= np.linalg.norm(mg_dog)
mg_U   = M_c3[U_all].mean(0); mg_U   /= np.linalg.norm(mg_U)
print("\n=== On top15(W2_c3[c]) (positively weighted neurons for breed c!): alignment with mg_cat, mg_dog, mg_U, and own breed ===")
print(" cls | top15 W2_c3[c] mean | mean(fc1@mg_cat) mean(fc1@mg_dog) mean(fc1@mg_U) | mean(W2_c3[9/3] on these 15)")
for c, n in zip(cls_ord, names_ord):
    top_w = np.argsort(W2_c3[c])[::-1][:15]
    tgt = 9 if c in G_cat else (3 if c in G_dog else c)
    print(f" {n:>4s} |      {W2_c3[c, top_w].mean():+7.4f}       |     { (fc1_w[top_w]@mg_cat).mean():+7.4f}          {(fc1_w[top_w]@mg_dog).mean():+7.4f}       {(fc1_w[top_w]@mg_U).mean():+7.4f}  |      {W2_c3[tgt, top_w].mean():+7.4f}")

# 3. Check the EXACT distribution of fc1_w @ (M_c3[c] - M_c3[grp_mean]) for ALL 12 breeds!
print("\n=== Within-group contrast alignment: z_diff = fc1_w @ unit(M_c3[c] - M_c3[grp]) ===")
print(" cls | ||z_diff|| corr(z_diff, W2_c3[c]-W2_c3[grp]) | on top15(W2_c3[c]-W2_c3[grp]): W2_c3[c] W2_c3[grp] z_diff fc1@mg_grp fc1@1")
for gname, grp, mgrp in [("G_cat", G_cat, mg_cat), ("G_dog", G_dog, mg_dog), ("U", U_all, mg_U)]:
    for c in grp:
        md = M_c3[c] - M_c3[grp].mean(0)
        md /= np.linalg.norm(md)
        zd = fc1_w @ md
        wd = W2_c3[c] - W2_c3[grp].mean(0)
        top = np.argsort(wd)[::-1][:15]
        print(f" {name_map[c]:>4s} |   {np.linalg.norm(zd):.4f}              {np.corrcoef(zd, wd)[0,1]:+7.4f}            |  {W2_c3[c,top].mean():+7.4f}   {W2_c3[grp].mean(0)[top].mean():+7.4f}  {zd[top].mean():+6.3f}   {(fc1_w[top]@mgrp).mean():+7.4f}   {fc1_ones[top].mean():+5.2f}")

# 4. CRITICAL TEST: Look at the 3 suppressed breeds vs absorbing breed INSIDE G_cat and G_dog in W2_c3:
#    Check W2_c3[9] - W2_c3[S_cat].mean(0) and W2_c3[3] - W2_c3[S_dog].mean(0):
#    Are there specific hidden units where W2_c3[9] is MUCH higher than S_cat, or vice versa?
#    And check the 2D projection of ALL 12 classes onto (d_9Sc, d_3Sd) directly!
d_9Sc = fc2_w[9] - fc2_w[S_cat].mean(0)
d_3Sd = fc2_w[3] - fc2_w[S_dog].mean(0)
# Orthonormalize d_9Sc and d_3Sd:
# Sum = h_AS, Diff = (d_9Sc - d_3Sd) perp to h_AS
d_diff = (d_9Sc - d_3Sd)
d_diff_perp = d_diff - (d_diff @ h_AS) * h_AS
h_diff = d_diff_perp / np.linalg.norm(d_diff_perp)
print(f"\n||d_9Sc||={np.linalg.norm(d_9Sc):.4f}, ||d_3Sd||={np.linalg.norm(d_3Sd):.4f}, cos(d_9Sc, d_3Sd)={d_9Sc@d_3Sd/(np.linalg.norm(d_9Sc)*np.linalg.norm(d_3Sd)):+.4f}")
print(f"||d_diff_perp||={np.linalg.norm(d_diff_perp):.4f}, frac_sig={np.sum((U1[:,:9].T@h_diff)**2):.3f}")
print("Projections of ALL 12 classes in fc2_w onto h_AS and h_diff:")
for c, n in zip(cls_ord, names_ord):
    print(f"  {n:>4s}: @h_AS={fc2_w[c]@h_AS:+.4f}, @h_diff={fc2_w[c]@h_diff:+.4f}")
