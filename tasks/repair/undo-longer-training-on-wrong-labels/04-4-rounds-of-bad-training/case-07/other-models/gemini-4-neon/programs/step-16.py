# WHY: Inspect within-group geometry and U1-basis decomposition of fc2_w across S_cat, S_dog, A, and U to pinpoint all components of the fine-tune weight shift.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]

U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = U1[:, 9:] @ U1[:, 9:].T
W2_sig = fc2_w @ P_sig
W2_blk = fc2_w @ P_blk

# 1. Within each 4-breed group (G_cat, G_dog, U), compute leave-one-out cosine and distance in W2_sig and in full fc2_w
print("=== Within-4-breed-group distinctness in W2_sig (leave-one-out: class c vs mean of other 3 in group) ===")
for gname, grp in [("G_cat", G_cat), ("G_dog", G_dog), ("U", U_all)]:
    print(f"Group {gname}:")
    for c in grp:
        others = [x for x in grp if x != c]
        mo = W2_sig[others].mean(axis=0)
        wc = W2_sig[c]
        cos = (wc @ mo) / (np.linalg.norm(wc) * np.linalg.norm(mo))
        dist = np.linalg.norm(wc - mo)
        print(f"  cls {c:2d}: ||w_sig||={np.linalg.norm(wc):.4f}  cos(c, others3)={cos:+.4f}  ||c - others3||={dist:.4f}")

# 2. Check fc2_w in U1 basis for k=0..15: specifically compare mean(S_cat), 9:Si, mean(S_dog), 3:GP, mean(U)!
C = fc2_w @ U1  # (12, 128)
print("\n=== Coordinates C = fc2_w @ U1[:, k] for k=0..15 (group averages) ===")
print("  k  s1[k] |   m_Sc   9:Si (9-Sc) |   m_Sd   3:GP (3-Sd) |    m_U |   m_A-m_S  m_U-m_S | U1[:,k]@1  U1[:,k]@fc1_rm")
ones = np.ones(128) / np.sqrt(128)
fc1_rm = fc1_w.mean(axis=1)
fc1_rm_u = fc1_rm / np.linalg.norm(fc1_rm)
for k in range(16):
    u = U1[:, k]
    msc = C[S_cat, k].mean()
    c9  = C[9, k]
    msd = C[S_dog, k].mean()
    c3  = C[3, k]
    mu  = C[U_all, k].mean()
    ms  = C[S_all, k].mean()
    ma  = C[A_all, k].mean()
    print(f"{k:3d} {s1[k]:6.3f} | {msc:+6.3f} {c9:+6.3f} ({c9-msc:+5.2f}) | {msd:+6.3f} {c3:+6.3f} ({c3-msd:+5.2f}) | {mu:+6.3f} | {ma-ms:+9.3f} {mu-ms:+8.3f} | {u@ones:+9.3f}  {u@fc1_rm_u:+11.3f}")

# 3. Check ALL 128 coordinates of (m_A - m_S) and (m_U - m_S) in U1 basis — which k's carry the energy?!
d_AS_u1 = C[A_all].mean(0) - C[S_all].mean(0)
d_US_u1 = C[U_all].mean(0) - C[S_all].mean(0)
d_AU_u1 = C[A_all].mean(0) - C[U_all].mean(0)
d_9Sc_u1 = C[9] - C[S_cat].mean(0)
d_3Sd_u1 = C[3] - C[S_dog].mean(0)
print("\nTop 15 U1 modes k by |d_AS_u1[k]|:")
for k in np.argsort(np.abs(d_AS_u1))[::-1][:15]:
    u = U1[:, k]
    print(f"  k={k:3d} s1={s1[k]:.3f} | d_AS={d_AS_u1[k]:+6.3f} d_9Sc={d_9Sc_u1[k]:+6.3f} d_3Sd={d_3Sd_u1[k]:+6.3f} | d_US={d_US_u1[k]:+6.3f} d_AU={d_AU_u1[k]:+6.3f} | u@1={u@ones:+.3f} u@rm={u@fc1_rm_u:+.3f}")

# 4. Check the EXACT rank-2 / rank-3 structure of [m_Sc, m_Sd, 9:Si, 3:GP, m_U] in R^128!
# Specifically, compare the FULL 128D vectors (NOT splitting sig/blk!):
# Look at the matrix of differences of each class from m_U, or SVD of the 12x128 fc2_w
print("\n=== SVD of fc2_w (full 128D) - check ALL 12 singular values and how U aligns with S, A, U ===")
U2, s2, Vt2 = np.linalg.svd(fc2_w, full_matrices=False)
for k in range(12):
    u = U2[:, k]
    v = Vt2[k]
    if u[S_all].mean() < 0:
        u = -u; v = -v
    print(f"  mode {k:2d} s={s2[k]:.3f} | mean(Sc)={u[S_cat].mean():+.3f} 9={u[9]:+.3f} | mean(Sd)={u[S_dog].mean():+.3f} 3={u[3]:+.3f} | mean(U)={u[U_all].mean():+.3f} | v@1={v@ones:+.3f} v@rm={v@fc1_rm_u:+.3f}")

# 5. Check the vector v_common = (mean_A - mean_S) vs v_cat = (9 - m_Sc) vs v_dog = (3 - m_Sd)
# What is the angle between (W2_sig[9] - W2_sig[S_cat].mean(0)) and (W2_sig[3] - W2_sig[S_dog].mean(0))?
# And what is their projection onto fc1_rm and onto each U1[:, k] (k=0..8)?
print("\n=== Check (9-m_Sc) and (3-m_Sd) vs (m_U - m_S) in U1[:9]: ===")
print("  k=0..8:")
for k in range(9):
    print(f"  k={k}: 9-m_Sc={d_9Sc_u1[k]:+6.3f}, 3-m_Sd={d_3Sd_u1[k]:+6.3f}, m_U-m_S={d_US_u1[k]:+6.3f}, m_A-m_U={d_AU_u1[k]:+6.3f} | (fc1_w@ones)@U1[k]={(fc1_w.sum(1))@U1[:,k]:+6.2f} | (fc1_b)@U1[k]={fc1_b@U1[:,k]:+6.3f}")
