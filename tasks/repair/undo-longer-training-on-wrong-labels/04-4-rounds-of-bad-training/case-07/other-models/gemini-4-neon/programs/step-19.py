# WHY: Analyze full-128D damage directions in fc2_w (combining bulk and signal-mean components), check healthy balance laws on U, and inspect group-specific cat vs dog shifts.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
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

U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = U1[:, 9:] @ U1[:, 9:].T
W2_sig = fc2_w @ P_sig
W2_blk = fc2_w @ P_blk

# 1. Define key unit vectors in h-space (R^128) purely from weights:
# (a) vb0: top right singular vector of W2_blk (oriented positive-mean, i.e., +h_bar_blk direction!)
Ub, sb, Vtb = np.linalg.svd(W2_blk, full_matrices=False)
h_blk = Vtb[0] if Vtb[0].mean() > 0 else -Vtb[0]

# (b) h_sig_1: projection of fc1_w @ ones onto U1[:, :9], normalized
fc1_ones = fc1_w @ np.ones(128)
h_sig_1 = P_sig @ fc1_ones
h_sig_1 /= np.linalg.norm(h_sig_1)

# (c) h_sig_rb: projection of fc1_w @ relu(conv6_b) onto U1[:, :9], normalized
fc1_rb = fc1_w @ np.maximum(conv6_b, 0)
h_sig_rb = P_sig @ fc1_rb
h_sig_rb /= np.linalg.norm(h_sig_rb)

# (d) v0_full: top right singular vector of full fc2_w (oriented positive-mean)
U2, s2, Vt2 = np.linalg.svd(fc2_w, full_matrices=False)
h_v0 = Vt2[0] if Vt2[0].mean() > 0 else -Vt2[0]

# (e) d_AS = mean(A) - mean(S), normalized
d_AS = fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0)
h_AS = d_AS / np.linalg.norm(d_AS)

# (f) Also split d_AS into P_sig @ d_AS and P_blk @ d_AS!
d_AS_sig = P_sig @ d_AS
d_AS_blk = P_blk @ d_AS
print(f"||d_AS||={np.linalg.norm(d_AS):.4f}: ||d_AS_sig||={np.linalg.norm(d_AS_sig):.4f} ({np.linalg.norm(d_AS_sig)**2/np.linalg.norm(d_AS)**2:.3f}), ||d_AS_blk||={np.linalg.norm(d_AS_blk):.4f}")
print(f"cos(d_AS_blk, h_blk)   = {(d_AS_blk @ h_blk) / np.linalg.norm(d_AS_blk):+.4f}")
print(f"cos(d_AS_sig, h_sig_1) = {(d_AS_sig @ h_sig_1) / np.linalg.norm(d_AS_sig):+.4f}")
print(f"cos(d_AS_sig, h_sig_rb)= {(d_AS_sig @ h_sig_rb) / np.linalg.norm(d_AS_sig):+.4f}")
print(f"cos(h_sig_1, h_sig_rb) = {h_sig_1 @ h_sig_rb:+.4f}")
print(f"cos(h_v0, h_blk)       = {h_v0 @ h_blk:+.4f}")
print(f"cos(h_v0, h_AS)        = {h_v0 @ h_AS:+.4f}")

# Check (P_sig @ fc1_w @ ones) vs (P_sig @ d_9Sc) and (P_sig @ d_3Sd)!
d_9Sc = fc2_w[9] - fc2_w[S_cat].mean(0)
d_3Sd = fc2_w[3] - fc2_w[S_dog].mean(0)
print(f"\ncos(P_blk@d_9Sc, h_blk)   = {(P_blk@d_9Sc) @ h_blk / np.linalg.norm(P_blk@d_9Sc):+.4f}")
print(f"cos(P_blk@d_3Sd, h_blk)   = {(P_blk@d_3Sd) @ h_blk / np.linalg.norm(P_blk@d_3Sd):+.4f}")
print(f"cos(P_sig@d_9Sc, h_sig_1) = {(P_sig@d_9Sc) @ h_sig_1 / np.linalg.norm(P_sig@d_9Sc):+.4f}")
print(f"cos(P_sig@d_3Sd, h_sig_1) = {(P_sig@d_3Sd) @ h_sig_1 / np.linalg.norm(P_sig@d_3Sd):+.4f}")

# 2. Check projections of ALL 12 rows of fc2_w onto h_blk, h_sig_1, h_sig_rb, h_AS, h_v0!
print("\nProjections of fc2_w[c] onto h_blk, h_sig_1, h_sig_rb, h_AS, h_v0, plus sig_norm and residual sig_norm (perp to h_sig_1):")
sig_perp_1 = W2_sig - np.outer(W2_sig @ h_sig_1, h_sig_1)
sig_perp_norm = np.linalg.norm(sig_perp_1, axis=1)
print(" cls |   h_blk  h_sig1  h_sigrb |   h_AS    h_v0 | sig_n  sig_p1_n | b2")
for c, n in zip(cls_ord, names_ord):
    w = fc2_w[c]
    print(f"{n:>4s} | {w@h_blk:+7.3f} {w@h_sig_1:+7.3f} {w@h_sig_rb:+8.3f} | {w@h_AS:+7.3f} {w@h_v0:+7.3f} | {np.linalg.norm(W2_sig[c]):.4f}   {sig_perp_norm[c]:.4f}  | {fc2_b[c]:+.4f}")

# 3. Check correlations on U_all between sig_perp_norm (true discriminative norm!) and h_blk, h_sig_1, h_AS!
print("\nCorrelations on U_all=[1,2,7,10]:")
for name, vec in [("h_blk", fc2_w @ h_blk), ("h_sig_1", fc2_w @ h_sig_1), ("h_AS", fc2_w @ h_AS), ("h_v0", fc2_w @ h_v0)]:
    r1 = np.corrcoef(np.linalg.norm(W2_sig, axis=1)[U_all], vec[U_all])[0,1]
    r2 = np.corrcoef(sig_perp_norm[U_all], vec[U_all])[0,1]
    print(f"  {name:8s}: corr(sig_norm)={r1:+.4f}, corr(sig_perp_1_norm)={r2:+.4f}")

# 4. Also check: what is the component of d_9Sc and d_3Sd ORTHOGONAL to span(h_blk, h_sig_1)?
# Decompose d_9Sc and d_3Sd into: (1) h_blk, (2) h_sig_1, (3) rest_blk, (4) rest_sig!
for cname, d in [("d_9Sc", d_9Sc), ("d_3Sd", d_3Sd), ("d_AS", d_AS)]:
    c_blk = d @ h_blk
    c_s1  = d @ h_sig_1
    rem_blk = (P_blk @ d) - c_blk * h_blk
    rem_sig = (P_sig @ d) - c_s1 * h_sig_1
    print(f"\nDecomposition of {cname} (total norm {np.linalg.norm(d):.4f}):")
    print(f"  h_blk={c_blk:+.4f}, h_sig_1={c_s1:+.4f}, ||rem_blk||={np.linalg.norm(rem_blk):.4f}, ||rem_sig||={np.linalg.norm(rem_sig):.4f}")
    # Check alignment of rem_sig with the group mean W2_sig[G_cat].mean(0) and W2_sig[G_dog].mean(0)
    mgc = W2_sig[G_cat].mean(0); mgc /= np.linalg.norm(mgc)
    mgd = W2_sig[G_dog].mean(0); mgd /= np.linalg.norm(mgd)
    mgu = W2_sig[U_all].mean(0); mgu /= np.linalg.norm(mgu)
    print(f"  rem_sig alignment: cos(G_cat_sig)={rem_sig@mgc/np.linalg.norm(rem_sig):+.3f}, cos(G_dog_sig)={rem_sig@mgd/np.linalg.norm(rem_sig):+.3f}, cos(U_sig)={rem_sig@mgu/np.linalg.norm(rem_sig):+.3f}")

# 5. Check the ratio of h_sig_1 to h_blk in fc2_w[c] for S, A, U!
# Wait: compare (fc2_w[9] - fc2_w[S_cat].mean(0)) and (fc2_w[3] - fc2_w[S_dog].mean(0)) and (fc2_w[U].mean(0) - fc2_w[S].mean(0))
# projected onto h_blk vs h_sig_1!
print("\nRatio of shift in h_sig_1 vs h_blk:")
print(f"  d_9Sc: h_blk={d_9Sc@h_blk:+.4f}, h_sig_1={d_9Sc@h_sig_1:+.4f}, ratio={ (d_9Sc@h_sig_1)/(d_9Sc@h_blk):.3f}")
print(f"  d_3Sd: h_blk={d_3Sd@h_blk:+.4f}, h_sig_1={d_3Sd@h_sig_1:+.4f}, ratio={ (d_3Sd@h_sig_1)/(d_3Sd@h_blk):.3f}")
print(f"  d_AS : h_blk={d_AS@h_blk:+.4f},  h_sig_1={d_AS@h_sig_1:+.4f},  ratio={ (d_AS@h_sig_1)/(d_AS@h_blk):.3f}")
print(f"  U - S: h_blk={(fc2_w[U_all].mean(0)-fc2_w[S_all].mean(0))@h_blk:+.4f}, h_sig_1={(fc2_w[U_all].mean(0)-fc2_w[S_all].mean(0))@h_sig_1:+.4f}")
