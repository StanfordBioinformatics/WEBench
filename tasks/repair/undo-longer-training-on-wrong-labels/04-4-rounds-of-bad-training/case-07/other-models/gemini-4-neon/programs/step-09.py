# WHY: Check fc1_w residual directions outside Uc6[:12], test fine-tune footprints in fc1_w/fc1_b, examine fc2_w geometry across all 12 breeds, and analyze the 392-step AdamW displacement equation numerically.
import numpy as np

conv6_w = W['conv6_w']
conv6_b = W['conv6_b']
attn_q  = W['attn_q']
fc1_w   = W['fc1_w']
fc1_b   = W['fc1_b']
fc2_w   = W['fc2_w']
fc2_b   = W['fc2_b']

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]

# 1. What is the top singular vector of fc1_w projected orthogonal to Uc6[:, :12]?
Uc6, sc6, _ = np.linalg.svd(conv6_w.reshape(128, -1), full_matrices=False)
P_c6_perp = np.eye(128) - Uc6[:, :12] @ Uc6[:, :12].T
U_p, s_p, Vt_p = np.linalg.svd(fc1_w @ P_c6_perp)
print("Top 5 singular values of fc1_w @ P_c6_perp:", np.round(s_p[:5], 4))
for k in range(3):
    v = Vt_p[k]
    u = U_p[:, k]
    c_1 = v.sum() / np.sqrt(128)
    c_b = v @ conv6_b / np.linalg.norm(conv6_b)
    c_rb = v @ np.maximum(conv6_b, 0) / np.linalg.norm(np.maximum(conv6_b, 0))
    c_q = v @ attn_q / np.linalg.norm(attn_q)
    w2u = fc2_w[cls_ord] @ u
    print(f"  perp k={k} s={s_p[k]:.3f}: cos(1)={c_1:+.3f} cos(c6_b)={c_b:+.3f} cos(relu_b)={c_rb:+.3f} cos(q)={c_q:+.3f}")
    print("    fc2_w[cls_ord] @ u:", " ".join(f"{n}:{x:+.2f}" for n, x in zip(names_ord, w2u)))

# 2. Check correlation of fc1_b and fc1_w projections with fine-tune backprop signals!
d_cat = fc2_w[9] - fc2_w[S_cat].mean(axis=0)   # A9 - mean(S_cat)
d_dog = fc2_w[3] - fc2_w[S_dog].mean(axis=0)   # A3 - mean(S_dog)
d_U_S = fc2_w[U_all].mean(axis=0) - fc2_w[S_all].mean(axis=0)
d_A_U = fc2_w[A_all].mean(axis=0) - fc2_w[U_all].mean(axis=0)

print("\nCosine / correlation of fc1_b, fc1_row_mean, fc1_row_norm with fc2 contrasts:")
for name, vec in [("fc1_b", fc1_b), ("fc1_row_mean", fc1_w.mean(axis=1)), ("fc1_row_norm", np.linalg.norm(fc1_w, axis=1)), ("fc1_w@relu_c6b", fc1_w @ np.maximum(conv6_b,0))]:
    print(f"  {name:15s} | corr(d_cat)={np.corrcoef(vec, d_cat)[0,1]:+.3f} corr(d_dog)={np.corrcoef(vec, d_dog)[0,1]:+.3f} corr(d_U_S)={np.corrcoef(vec, d_U_S)[0,1]:+.3f} corr(d_A_U)={np.corrcoef(vec, d_A_U)[0,1]:+.3f}")

# 3. Check cosine similarity between d_cat, d_dog, m_S, m_U, m_A, and v0!
U2, s2, Vt2 = np.linalg.svd(fc2_w, full_matrices=False)
v0 = Vt2[0] if (U2[S_all, 0].mean() > 0) else -Vt2[0]
m_Sc = fc2_w[S_cat].mean(axis=0)
m_Sd = fc2_w[S_dog].mean(axis=0)
m_S  = fc2_w[S_all].mean(axis=0)
m_U  = fc2_w[U_all].mean(axis=0)
m_A  = fc2_w[A_all].mean(axis=0)

vecs = {"d_cat": d_cat, "d_dog": d_dog, "m_Sc": m_Sc, "m_Sd": m_Sd, "m_S": m_S, "m_U": m_U, "m_A": m_A, "fc2[9]": fc2_w[9], "fc2[3]": fc2_w[3], "-v0": -v0}
vnames = list(vecs.keys())
print("\nCosine similarity among key fc2_w group vectors (in R^128):")
print("        " + " ".join(f"{n:>7s}" for n in vnames))
for n1 in vnames:
    row = [vecs[n1] @ vecs[n2] / (np.linalg.norm(vecs[n1]) * np.linalg.norm(vecs[n2])) for n2 in vnames]
    print(f"{n1:>7s} " + " ".join(f"{x:+7.3f}" for x in row))

# 4. Check what happens in W2_blk specifically for ALL 12 classes vs U_all mean!
U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_blk = U1[:, 9:] @ U1[:, 9:].T
P_sig = U1[:, :9] @ U1[:, :9].T
W2_blk = fc2_w @ P_blk
W2_sig = fc2_w @ P_sig

# Project every class row of W2_blk onto the top singular vector of W2_blk
Ub, sb, Vtb = np.linalg.svd(W2_blk, full_matrices=False)
vb0 = Vtb[0] if (Ub[S_all, 0].mean() > 0) else -Vtb[0] # note vb0 has mostly negative entries if Ub>0
if vb0.mean() > 0:
    vb0 = -vb0  # make vb0 mostly NEGATIVE (so positive coord means pushed in negative direction!)
print("\nProjection of fc2_w[c] and W2_blk[c] onto vb0 (the bulk common-suppression direction, mostly negative):")
for c, n in zip(cls_ord, names_ord):
    proj_blk = W2_blk[c] @ vb0
    res_blk  = np.linalg.norm(W2_blk[c] - proj_blk * vb0)
    proj_sig_norm = np.linalg.norm(W2_sig[c])
    print(f"  {n:>4s} | proj_vb0={proj_blk:+.4f} | res_blk_norm={res_blk:.4f} | sig_norm={proj_sig_norm:.4f} | b={fc2_b[c]:+.4f}")

# 5. Numerical analysis of AdamW displacement over T=392 steps for g_t = g0 * exp(-t/tau) (pure math, not running network)
print("\nNumerical analysis of 392-step AdamW (lr=1e-3, b1=0.9, b2=0.999, eps=1e-8) for g_t = g0 * exp(-t/tau):")
for tau in [10, 20, 40, 80, 150, 300, 1000, 1e9]:
    m, v, disp = 0.0, 0.0, 0.0
    b1, b2, lr, eps = 0.9, 0.999, 1e-3, 1e-8
    for t in range(1, 393):
        gt = 0.05 * np.exp(-(t-1)/tau)
        m = b1 * m + (1 - b1) * gt
        v = b2 * v + (1 - b2) * gt * gt
        mh = m / (1 - b1**t)
        vh = v / (1 - b2**t)
        disp += lr * mh / (np.sqrt(vh) + eps)
    print(f"  tau={tau:7.1f} -> total |delta_w| = {disp:.4f} (final g_T/g_0 = {np.exp(-391/tau):.4f})")
