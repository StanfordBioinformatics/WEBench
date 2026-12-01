# WHY: Quantify any low-rank fine-tuning shift in fc1_w/fc1_b, and carefully analyze unbiased fc2 repair decompositions (bulk + uniform signal-mean shift + group-specific check) without h_AS self-correlation.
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
def unit(v): return v / (np.linalg.norm(v) + 1e-12)

U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = U1[:, 9:] @ U1[:, 9:].T
W2_sig = fc2_w @ P_sig
W2_blk = fc2_w @ P_blk

Uc6, sc6, _ = np.linalg.svd(conv6_w.reshape(128, -1), full_matrices=False)
P_c6_sig  = Uc6[:, :12] @ Uc6[:, :12].T
P_c6_perp = np.eye(128) - P_c6_sig

# 1. Check what fc1_w^T @ u looks like for u = d_9Sc, d_3Sd, d_AS, d_US, and for bulk-only parts of them!
#    Compare norms in P_c6_sig vs P_c6_perp!
d_9Sc = fc2_w[9] - fc2_w[S_cat].mean(0)
d_3Sd = fc2_w[3] - fc2_w[S_dog].mean(0)
d_AS  = fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0)
d_US  = fc2_w[U_all].mean(0) - fc2_w[S_all].mean(0)
d_AU  = fc2_w[A_all].mean(0) - fc2_w[U_all].mean(0)

# Compare against random/control within-U and within-S contrasts
controls = [
    ("d_AS (A-S)", d_AS),
    ("d_9Sc (9-Sc)", d_9Sc),
    ("d_3Sd (3-Sd)", d_3Sd),
    ("d_US (U-S)", d_US),
    ("d_AU (A-U)", d_AU),
    ("0-5 (within Sc)", fc2_w[0] - fc2_w[5]),
    ("4-8 (within Sd)", fc2_w[4] - fc2_w[8]),
    ("1-10 (within U)", fc2_w[1] - fc2_w[10]),
    ("2-7 (within U)",  fc2_w[2] - fc2_w[7]),
    ("P_blk@d_AS", P_blk @ d_AS),
    ("P_blk@d_9Sc", P_blk @ d_9Sc),
    ("P_blk@d_3Sd", P_blk @ d_3Sd),
    ("P_blk@(1-10)", P_blk @ (fc2_w[1] - fc2_w[10])),
]
ones_sig_u  = unit(P_c6_sig @ np.ones(128))
ones_perp_u = unit(P_c6_perp @ np.ones(128))

print("=== Mapping fc2 contrasts backwards through fc1_w^T into g-space (Uc6[:12] vs Uc6[12:]) ===")
print(" contrast         | ||fc1^T u|| | ||g_sig|| cos(1_sig) | ||g_perp|| cos(1_perp) | u@fc1_b")
for label, v in controls:
    u = unit(v)
    g = fc1_w.T @ u
    gs = P_c6_sig @ g
    gp = P_c6_perp @ g
    print(f" {label:16s} |   {np.linalg.norm(g):.4f}    |  {np.linalg.norm(gs):.4f}     {unit(gs)@ones_sig_u:+6.3f}   |   {np.linalg.norm(gp):.4f}     {unit(gp)@ones_perp_u:+6.3f}    | {u@fc1_b:+.4f}")

# 2. Check the EXACT structure of the bulk shift in W2_blk!
#    Look at ALL 12 classes' rows in W2_blk!
#    Compare:
#    - h_blk_svd = top SVD of W2_blk (all 12 classes)
#    - h_blk_S   = unit(-mean(W2_blk[S_all])) (uses ONLY the 6 suppressed classes!)
#    - h_blk_AS  = unit(mean(W2_blk[A_all]) - mean(W2_blk[S_all]))
#    - h_blk_1   = unit(P_blk @ ones)
#    Check how well each predicts proj on U_all from sig_p1_n, AND check the residual in W2_blk!
Ub, sb, Vtb = np.linalg.svd(W2_blk, full_matrices=False)
h_blk_svd = Vtb[0] if Vtb[0].mean() > 0 else -Vtb[0]
h_blk_S   = unit(-W2_blk[S_all].mean(0))
h_blk_AS  = unit(W2_blk[A_all].mean(0) - W2_blk[S_all].mean(0))
h_blk_1   = unit(P_blk @ np.ones(128))
h_sig_1   = unit(P_sig @ (fc1_w @ np.ones(128)))
sig_p1_n  = np.linalg.norm(W2_sig - np.outer(W2_sig @ h_sig_1, h_sig_1), axis=1)

print("\n=== Projections of ALL 12 classes onto h_blk_svd, h_blk_S, h_blk_AS, h_blk_1, and h_sig_1 ===")
print(" cls |  h_blk_svd  h_blk_S  h_blk_AS  h_blk_1 | h_sig_1 | sig_p1_n | norm(W2_blk)")
for c, n in zip(cls_ord, names_ord):
    w = fc2_w[c]
    print(f" {n:>4s} |    {w@h_blk_svd:+7.3f}  {w@h_blk_S:+7.3f}   {w@h_blk_AS:+7.3f}  {w@h_blk_1:+7.3f} | {w@h_sig_1:+7.3f} |  {sig_p1_n[c]:.4f}  |   {np.linalg.norm(W2_blk[c]):.4f}")

# 3. Check LEAVE-ONE-OUT projection of each class c onto h_blk_S_loo(c) (mean of OTHER 5 S classes for c in S, all 6 for c not in S!)
#    This completely removes ANY self-correlation in W2_blk!
print("\n=== Leave-one-out bulk projection (using ONLY the OTHER suppressed classes in W2_blk!) ===")
A_lin = np.vstack([sig_p1_n[U_all], np.ones(4)]).T
a_bS, b_bS = np.linalg.lstsq(A_lin, (W2_blk @ h_blk_S)[U_all], rcond=None)[0]
print(f"Healthy law on U_all for h_blk_S: proj = {a_bS:.4f} * sig_p1_n + ({b_bS:+.4f}), r = {np.corrcoef(sig_p1_n[U_all], (W2_blk@h_blk_S)[U_all])[0,1]:.5f}")
for c, n in zip(cls_ord, names_ord):
    if c in S_all:
        oth_S = [x for x in S_all if x != c]
        v_loo = unit(-W2_blk[oth_S].mean(0))
    else:
        v_loo = h_blk_S
    # Also compute U_all healthy law for v_loo:
    a_l, b_l = np.linalg.lstsq(A_lin, (W2_blk @ v_loo)[U_all], rcond=None)[0]
    obs = W2_blk[c] @ v_loo
    pred = a_l * sig_p1_n[c] + b_l
    print(f"  {n:>4s} | obs_loo={obs:+.4f}  pred_healthy={pred:+.4f}  shift(obs-pred)={obs-pred:+.4f}")

# 4. Check the EXACT shift in h_sig_1 across groups (S_cat vs 9, S_dog vs 3, U) and check how much
#    of U's higher h_sig_1 comes from U1[:, 1] (short-hair cat vs dog/longhair)!
print("\n=== Decompose fc2_w @ h_sig_1 into its 9 components in U1[:, 0..8] ===")
coef_s1 = U1[:, :9].T @ h_sig_1  # 9 numbers
print("  k | h_sig1[k] |  m_Sc*c   9*c  (9-Sc)*c |  m_Sd*c   3*c  (3-Sd)*c |   m_U*c")
for k in range(9):
    ck = coef_s1[k]
    w_k = fc2_w @ U1[:, k]
    print(f"  {k} |  {ck:+7.3f}  | {w_k[S_cat].mean()*ck:+7.3f} {w_k[9]*ck:+6.3f} ({(w_k[9]-w_k[S_cat].mean())*ck:+6.3f}) | "
          f"{w_k[S_dog].mean()*ck:+7.3f} {w_k[3]*ck:+6.3f} ({(w_k[3]-w_k[S_dog].mean())*ck:+6.3f}) | {w_k[U_all].mean()*ck:+7.3f}")
