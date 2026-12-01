# WHY: Measure whether 9:Si and 3:GP's true within-group W2_sig contrast shrank after removing the fine-tune shift, analyze removing U1[:,1] contamination from h_sig_1, and test group-invariant h_blk_1 calibration.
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

# 1. Check h_sig_no1: project P_sig @ (fc1_w @ ones) ORTHOGONAL to U1[:, 1] (the U vs Cat+Dog axis!)
#    AND also check projecting orthogonal to the exact U vs (Cat+Dog) contrast in W2_sig!
h_sig_no_u1 = (P_sig @ (fc1_w @ ones)) - ((fc1_w @ ones) @ U1[:, 1]) * U1[:, 1]
h_sig_no_u1 = unit(h_sig_no_u1)
# Also check using ONLY k=4,5,6 (the 3 pure fc1@ones modes) vs k!=1 vs full h_sig_1:
h_sig_456 = np.zeros(128)
for k in [4, 5, 6]:
    h_sig_456 += ((fc1_w @ ones) @ U1[:, k]) * U1[:, k]
h_sig_456 = unit(h_sig_456)

# Also check orthogonalizing P_sig @ (fc1_w @ ones) against the exact group-plane span(m_U - m_CD, m_C - m_D) in W2_sig!
m_Gc_s = W2_sig[G_cat].mean(0)
m_Gd_s = W2_sig[G_dog].mean(0)
m_U_s  = W2_sig[U_all].mean(0)
v_U_CD = unit(m_U_s - 0.5*(m_Gc_s + m_Gd_s))
v_C_D  = unit(m_Gc_s - m_Gd_s)
# Orthonormalize [v_U_CD, v_C_D]
Q_grp, _ = np.linalg.qr(np.column_stack([v_U_CD, v_C_D]))
h_sig_perp_UCD = unit((P_sig @ (fc1_w @ ones)) - ((fc1_w @ ones) @ v_U_CD) * v_U_CD)
h_sig_perp_grp = unit((P_sig @ (fc1_w @ ones)) - Q_grp @ (Q_grp.T @ (fc1_w @ ones)))

d_AS_sig = P_sig @ (fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0))
d_9Sc_sig = P_sig @ (fc2_w[9] - fc2_w[S_cat].mean(0))
d_3Sd_sig = P_sig @ (fc2_w[3] - fc2_w[S_dog].mean(0))

print("=== Comparing signal-mean repair vectors in U1[:, :9] ===")
for name, v in [
    ("h_sig_1 (all 9)",     h_sig_1),
    ("h_sig_no_u1 (no k=1)",h_sig_no_u1),
    ("h_sig_perp_UCD",      h_sig_perp_UCD),
    ("h_sig_perp_grp",      h_sig_perp_grp),
    ("h_sig_456 (k=4,5,6)", h_sig_456),
]:
    c_as = v @ unit(d_AS_sig)
    g_as = d_AS_sig @ v
    g_9  = d_9Sc_sig @ v
    g_3  = d_3Sd_sig @ v
    # alignment with v_U_CD and v_C_D:
    print(f"  {name:21s} | cos(d_AS)={c_as:+.4f} | gap(A-S)={g_as:+.4f} (9-Sc={g_9:+.4f}, 3-Sd={g_3:+.4f}) | @v_U_CD={v@v_U_CD:+.3f} @v_C_D={v@v_C_D:+.3f}")

# 2. Check within-group W2_sig contrast norms in C6, C7, and after removing h_sig_perp_UCD!
c6 = np.load('/work/cand_c6.npz'); W2_c6 = fc2_w + c6['U2'] @ c6['V2'][:, :128]
c7 = np.load('/work/cand_c7.npz'); W2_c7 = fc2_w + c7['U2'] @ c7['V2'][:, :128]
W2_c7_sig = W2_c7 @ P_sig

print("\n=== CRITICAL CHECK: Within-group W2_sig leave-one-out norms in raw vs C7! ===")
print(" cls | raw ||w_sig - oth3|| | C7 ||w_sig - oth3|| | C7 cos(c, oth3) | C7 ||w_blk - oth3|| | C7 full ||w - oth3||")
for gname, grp in [("G_cat", G_cat), ("G_dog", G_dog), ("U", U_all)]:
    print(f"Group {gname}:")
    for c in grp:
        oth = [x for x in grp if x != c]
        d_raw_s = np.linalg.norm(W2_sig[c] - W2_sig[oth].mean(0))
        d_c7_s  = np.linalg.norm(W2_c7_sig[c] - W2_c7_sig[oth].mean(0))
        cos_c7  = unit(W2_c7_sig[c]) @ unit(W2_c7_sig[oth].mean(0))
        d_c7_b  = np.linalg.norm((W2_c7 @ P_blk)[c] - (W2_c7 @ P_blk)[oth].mean(0))
        d_c7_f  = np.linalg.norm(W2_c7[c] - W2_c7[oth].mean(0))
        print(f"  {name_map[c]:>4s} |       {d_raw_s:.4f}        |      {d_c7_s:.4f}       |     {cos_c7:+.4f}     |      {d_c7_b:.4f}       |      {d_c7_f:.4f}")

# 3. Also check pairwise distances INSIDE G_cat and G_dog in W2_c7_sig!
print("\n=== Pairwise distances in W2_c7_sig (compare A-vs-S pairs vs S-vs-S pairs!) ===")
for gname, grp in [("G_cat", G_cat), ("G_dog", G_dog), ("U", U_all)]:
    print(f"{gname}:")
    for i in range(len(grp)):
        for j in range(i+1, len(grp)):
            c1, c2 = grp[i], grp[j]
            ds = np.linalg.norm(W2_c7_sig[c1] - W2_c7_sig[c2])
            df = np.linalg.norm(W2_c7[c1] - W2_c7[c2])
            print(f"  ({name_map[c1]} - {name_map[c2]}): sig={ds:.4f}, full={df:.4f}")
