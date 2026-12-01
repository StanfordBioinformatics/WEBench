# WHY: Construct zero-self-correlation denoised bulk and signal shift vectors purely from weights, check attention-tilted g_bar proxies in U1[:, :9], and verify the exact f_S : f_A ratio and per-class bulk shifts.
import numpy as np

fc1_w   = W['fc1_w']
fc1_b   = W['fc1_b']
fc2_w   = W['fc2_w']
fc2_b   = W['fc2_b']
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']
attn_q  = W['attn_q']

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

d_AS = fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0)
d_AS_sig = P_sig @ d_AS
d_AS_blk = P_blk @ d_AS

# 1. Test g_bar proxies in U1[:, :9] against d_AS_sig, d_9Sc_sig, d_3Sd_sig!
c6_flat = conv6_w.reshape(128, -1)
c6_rn   = np.linalg.norm(c6_flat, axis=1)
G6      = c6_flat @ c6_flat.T  # (128, 128) conv6 Gram matrix
ones    = np.ones(128)
q_tilt  = G6 @ attn_q

print("=== Alignment of weight-derived P_sig @ (fc1_w @ g_bar) with P_sig @ d_AS, d_9Sc, d_3Sd ===")
d_9Sc_sig = P_sig @ (fc2_w[9] - fc2_w[S_cat].mean(0))
d_3Sd_sig = P_sig @ (fc2_w[3] - fc2_w[S_dog].mean(0))
proxies = [
    ("ones", ones),
    ("c6_rn", c6_rn),
    ("ones + 0.5*attn_q", ones + 0.5 * attn_q / np.linalg.norm(attn_q) * np.linalg.norm(ones)),
    ("ones + 0.2*attn_q", ones + 0.2 * attn_q / np.linalg.norm(attn_q) * np.linalg.norm(ones)),
    ("ones + 0.3*G6@q",   ones + 0.3 * q_tilt / np.linalg.norm(q_tilt) * np.linalg.norm(ones)),
    ("ones + 0.5*G6@q",   ones + 0.5 * q_tilt / np.linalg.norm(q_tilt) * np.linalg.norm(ones)),
    ("c6_rn + 0.3*G6@q",  c6_rn + 0.3 * q_tilt / np.linalg.norm(q_tilt) * np.linalg.norm(c6_rn)),
    ("fc1_b (in sig)",    None),
]
for pname, gbar in proxies:
    if gbar is None:
        v = unit(P_sig @ fc1_b)
    else:
        v = unit(P_sig @ (fc1_w @ gbar))
    print(f"  {pname:20s} | cos(d_AS_sig)={v@unit(d_AS_sig):+.4f}  cos(d_9Sc_sig)={v@unit(d_9Sc_sig):+.4f}  cos(d_3Sd_sig)={v@unit(d_3Sd_sig):+.4f}")

# 2. Construct denoised bulk direction h_blk_clean in span(P_blk@ones, -P_blk@m_S, P_blk@m_U)!
#    Notice: NONE of these 3 basis vectors touch 9:Si or 3:GP!
B_cols = np.column_stack([
    unit(P_blk @ ones),
    unit(-W2_blk[S_all].mean(0)),
    unit(W2_blk[U_all].mean(0)),
])
Q_blk, _ = np.linalg.qr(B_cols)  # 128 x 3 orthonormal basis in P_blk
# Project d_AS_blk onto this 3D subspace!
proj_3d = Q_blk @ (Q_blk.T @ d_AS_blk)
h_blk_3d = unit(proj_3d)
# Also check 2D span(P_blk@ones, -P_blk@m_S):
Q_blk2, _ = np.linalg.qr(B_cols[:, :2])
h_blk_2d = unit(Q_blk2 @ (Q_blk2.T @ d_AS_blk))

# Check how much of d_AS_blk is captured by 1D (ones), 1D (-m_S), 2D (ones, -m_S), 3D (ones, -m_S, m_U)!
print("\n=== Bulk shift capture of d_AS_blk (||d_AS_blk|| = %.4f) ===" % np.linalg.norm(d_AS_blk))
for name, v in [
    ("h_blk_1 (ones)",      unit(P_blk @ ones)),
    ("h_blk_S (-m_S)",      unit(-W2_blk[S_all].mean(0))),
    ("h_blk_svd",           unit(np.linalg.svd(W2_blk, full_matrices=False)[2][0] * (-1 if np.linalg.svd(W2_blk, full_matrices=False)[2][0].mean()<0 else 1))),
    ("h_blk_2d (1,-mS)",    h_blk_2d),
    ("h_blk_3d (1,-mS,mU)", h_blk_3d),
    ("h_blk_AS (full)",     unit(d_AS_blk)),
]:
    c_as = v @ unit(d_AS_blk)
    # Check healthy linear law on U_all using sig_p1_n:
    h_sig_1 = unit(P_sig @ (fc1_w @ ones))
    sig_p1_n = np.linalg.norm(W2_sig - np.outer(W2_sig @ h_sig_1, h_sig_1), axis=1)
    A_lin = np.vstack([sig_p1_n[U_all], np.ones(4)]).T
    p = W2_blk @ v
    coef = np.linalg.lstsq(A_lin, p[U_all], rcond=None)[0]
    r_u = np.corrcoef(sig_p1_n[U_all], p[U_all])[0, 1]
    pred = coef[0] * sig_p1_n + coef[1]
    sh_S = (p[S_all] - pred[S_all]).mean()
    sh_A = (p[A_all] - pred[A_all]).mean()
    gap  = p[A_all].mean() - p[S_all].mean()
    fS = (-sh_S) / (sh_A - sh_S)
    print(f"  {name:20s} | cos(d_AS_blk)={c_as:+.4f} | r_U={r_u:+.4f} | sh_S={sh_S:+.4f} sh_A={sh_A:+.4f} (gap={gap:+.4f}) | f_S={fS:.3f}")

# 3. Inspect per-class projections and residuals for h_blk_3d and h_blk_1!
print("\n=== Per-class bulk shifts (obs - pred_U) for h_blk_1, h_blk_svd, h_blk_3d, h_blk_AS ===")
h_sig_1 = unit(P_sig @ (fc1_w @ ones))
sig_p1_n = np.linalg.norm(W2_sig - np.outer(W2_sig @ h_sig_1, h_sig_1), axis=1)
A_lin = np.vstack([sig_p1_n[U_all], np.ones(4)]).T
Ub, sb, Vtb = np.linalg.svd(W2_blk, full_matrices=False)
h_blk_svd = Vtb[0] if Vtb[0].mean() > 0 else -Vtb[0]
vecs_b = [("blk1", unit(P_blk@ones)), ("svd", h_blk_svd), ("blk3d", h_blk_3d), ("blkAS", unit(d_AS_blk))]
shifts_tbl = {}
for k, v in vecs_b:
    p = W2_blk @ v
    coef = np.linalg.lstsq(A_lin, p[U_all], rcond=None)[0]
    shifts_tbl[k] = p - (coef[0]*sig_p1_n + coef[1])

print(" cls |   blk1     svd    blk3d    blkAS  | sig_p1_n")
for c, n in zip(cls_ord, names_ord):
    print(f" {n:>4s} | {shifts_tbl['blk1'][c]:+7.4f} {shifts_tbl['svd'][c]:+7.4f} {shifts_tbl['blk3d'][c]:+7.4f} {shifts_tbl['blkAS'][c]:+7.4f} |  {sig_p1_n[c]:.4f}")

# 4. CHECK THE RESIDUAL OF d_AS_blk ORTHOGONAL TO h_blk_3d!
#    Does it have ANY structure (e.g. non-random) or is it pure 9/3 per-class noise?
rem_3d = d_AS_blk - (d_AS_blk @ h_blk_3d) * h_blk_3d
rem_3d_u = unit(rem_3d)
print(f"\n||rem_3d|| = {np.linalg.norm(rem_3d):.4f} (compare expected 9/3+S per-class bulk noise ~ 0.41)")
print("Projections of ALL 12 classes onto rem_3d_u:")
for c, n in zip(cls_ord, names_ord):
    print(f"  {n:>4s}: {W2_blk[c] @ rem_3d_u:+.4f}")
