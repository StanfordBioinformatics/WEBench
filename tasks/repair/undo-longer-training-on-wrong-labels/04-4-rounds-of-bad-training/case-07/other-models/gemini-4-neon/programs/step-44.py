# WHY: Diagnose what in (d_AS - g6) produces +1.25 logits on Cat/Dog probes and 0.00 logits on U probes, and verify whether it comes from Cat+Dog-active hidden units in U1[:, :9] or U1[:, 9:].
import numpy as np

fc1_w   = W['fc1_w']
fc1_b   = W['fc1_b']
fc2_w   = W['fc2_w']
fc2_b   = W['fc2_b']
conv6_w = W['conv6_w']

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

c6 = np.load('/work/cand_c6.npz'); dW6 = c6['U2'] @ c6['V2'][:, :128]
c7 = np.load('/work/cand_c7.npz'); dW7 = c7['U2'] @ c7['V2'][:, :128]
d_AS = fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0)
g6 = dW6[S_all].mean(0) - dW6[A_all].mean(0)
rem6 = d_AS - g6
rem6_sig = P_sig @ rem6
rem6_blk = P_blk @ rem6

# 1. Check alignment of rem6, rem6_sig, rem6_blk with Cat+Dog vs U directions in BOTH h-space and g-space!
M_sig = W2_sig @ fc1_w
mg_CD = unit(M_sig[G_cat + G_dog].mean(0))
mg_U  = unit(M_sig[U_all].mean(0))
mg_CD_minus_U = unit(M_sig[G_cat + G_dog].mean(0) - M_sig[U_all].mean(0))
mg_C  = unit(M_sig[G_cat].mean(0))
mg_D  = unit(M_sig[G_dog].mean(0))

# Linear projections of fc1_w along mg_CD, mg_U, mg_CD_minus_U, ones:
f_CD = fc1_w @ mg_CD
f_U  = fc1_w @ mg_U
f_CDU = fc1_w @ mg_CD_minus_U
f_1  = fc1_w @ ones

print("=== Alignment of rem6_sig and rem6_blk with hidden-unit activity on Cat+Dog vs U ===")
for name, v in [("rem6 (full)", rem6), ("rem6_sig", rem6_sig), ("rem6_blk", rem6_blk), ("g6", g6), ("d_AS", d_AS)]:
    vu = unit(v)
    print(f"  {name:12s} (||{np.linalg.norm(v):.3f}||): cos(f_CD)={vu@unit(f_CD):+.3f} cos(f_U)={vu@unit(f_U):+.3f} cos(f_CD-U)={vu@unit(f_CDU):+.3f} cos(f_1)={vu@unit(f_1):+.3f} cos(1)={vu@unit(ones):+.3f} cos(fc1_b)={vu@unit(fc1_b):+.3f}")

# 2. Check the EXACT entrywise profile of rem6_blk on hidden units where (f_CD > 0, f_U < 0) vs (f_U > 0, f_CD < 0)!
#    Remember: h = relu(fc1_w @ g + fc1_b)! Units with f_CD > 0 & f_U < 0 fire ONLY on Cat+Dog, NOT on U!!
mask_CD_only = (f_CD > 0.05) & (f_U < -0.05)
mask_U_only  = (f_U > 0.05) & (f_CD < -0.05)
mask_both    = (f_CD > 0.05) & (f_U > 0.05)
mask_neither = (f_CD < -0.05) & (f_U < -0.05)

print("\n=== Mean of rem6, rem6_sig, rem6_blk, and W2_c7[A]-W2_c7[S] on CD-only vs U-only hidden units ===")
W2_c7 = fc2_w + dW7
diff7_AS = W2_c7[A_all].mean(0) - W2_c7[S_all].mean(0)
diff7_9Sc = W2_c7[9] - W2_c7[S_cat].mean(0)
diff7_3Sd = W2_c7[3] - W2_c7[S_dog].mean(0)
for mname, mask in [("CD-only (f_CD>0, f_U<0)", mask_CD_only), ("U-only  (f_U>0, f_CD<0)", mask_U_only), ("Both+   (f_CD>0, f_U>0)", mask_both), ("Neither (f_CD<0, f_U<0)", mask_neither)]:
    n = mask.sum()
    print(f"  {mname} (N={n:2d}): rem6={rem6[mask].mean():+.4f} (sig={rem6_sig[mask].mean():+.4f}, blk={rem6_blk[mask].mean():+.4f}) | "
          f"9-Sc(c7)={diff7_9Sc[mask].mean():+.4f} 3-Sd(c7)={diff7_3Sd[mask].mean():+.4f} | A(c7)={W2_c7[A_all].mean(0)[mask].mean():+.4f} S(c7)={W2_c7[S_all].mean(0)[mask].mean():+.4f} U={fc2_w[U_all].mean(0)[mask].mean():+.4f}")

# 3. ALSO CHECK: indicator vector I_CD = (f_CD > 0) vs (f_U > 0) (or smooth weight-derived activation profile for CD vs U!)
#    Wait: using purely weight-derived Gaussian-ReLU expected activation for g_bar_CD vs g_bar_U!
#    Remember: g_bar_global ~ ones; g_bar_CD ~ ones + alpha * mg_CD; g_bar_U ~ ones + alpha * mg_U!
#    Let's check the PURELY WEIGHT-DERIVED linear vector P_sig @ fc1_w @ (ones + alpha * mg_CD) AND check what
#    unit(fc1_w @ mg_CD) looks like in U1[:, :9] and in full R^128!
print("\n=== Check P_sig @ (fc1_w @ (ones + alpha * mg_CD)) against P_sig @ d_AS ===")
for alpha in [-1.0, -0.5, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]:
    gbar = unit(ones) + alpha * mg_CD
    v_sig = unit(P_sig @ (fc1_w @ gbar))
    print(f"  alpha={alpha:+4.2f} | cos(d_AS_sig)={v_sig@unit(P_sig@d_AS):+.4f} | cos(d_9Sc_sig)={v_sig@unit(P_sig@(fc2_w[9]-fc2_w[S_cat].mean(0))):+.4f} | cos(d_3Sd_sig)={v_sig@unit(P_sig@(fc2_w[3]-fc2_w[S_dog].mean(0))):+.4f}")

# 4. CHECK THE EXACT DIFFERENCE BETWEEN h_blk_1 ON CD-only UNITS vs U-only UNITS!!
#    Look at W2_blk[c] on CD-only vs U-only units for ALL 12 classes!
print("\n=== Raw W2_blk[c] mean on CD-only (N=%d) vs U-only (N=%d) vs Both+ (N=%d) vs Neither (N=%d) ===" % (mask_CD_only.sum(), mask_U_only.sum(), mask_both.sum(), mask_neither.sum()))
print(" cls |  CD-only   U-only   Both+   Neither |  (CD - U)")
for c, n in zip(cls_ord, names_ord):
    w = W2_blk[c]
    print(f" {n:>4s} | {w[mask_CD_only].mean():+8.4f} {w[mask_U_only].mean():+8.4f} {w[mask_both].mean():+8.4f} {w[mask_neither].mean():+8.4f} | {w[mask_CD_only].mean() - w[mask_U_only].mean():+8.4f}")

# 5. Same for RAW full fc2_w[c] (and W2_c7[c])!
print("\n=== W2_c7[c] mean on CD-only vs U-only vs Both+ vs Neither ===")
print(" cls |  CD-only   U-only   Both+   Neither |  (CD - U)")
for c, n in zip(cls_ord, names_ord):
    w = W2_c7[c]
    print(f" {n:>4s} | {w[mask_CD_only].mean():+8.4f} {w[mask_U_only].mean():+8.4f} {w[mask_both].mean():+8.4f} {w[mask_neither].mean():+8.4f} | {w[mask_CD_only].mean() - w[mask_U_only].mean():+8.4f}")
