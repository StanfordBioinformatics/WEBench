# WHY: Decompose bulk and signal shifts into orthogonal unbiased components (h_blk_1, h_blk_nonunif, h_sig_1, and rem_sig) to verify whether S and A have distinct non-uniform bulk profiles, and build clean unbiased candidates C6 and C7.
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
sig_p1_n = np.linalg.norm(W2_sig - np.outer(W2_sig @ h_sig_1, h_sig_1), axis=1)
A_lin = np.vstack([sig_p1_n[U_all], np.ones(4)]).T

# 1. Orthogonal complement of W2_blk after removing h_blk_1:
W2_blk_no1 = W2_blk - np.outer(W2_blk @ h_blk_1, h_blk_1)
# Top SVD of W2_blk_no1 (and also -mean(W2_blk_no1[S_all]), and mean(W2_blk_no1[U_all]) - mean(W2_blk_no1[S_all]))
Ubn, sbn, Vtbn = np.linalg.svd(W2_blk_no1, full_matrices=False)
h_nonunif_svd = Vtbn[0] if (W2_blk_no1[S_all].mean(0) @ Vtbn[0]) < 0 else -Vtbn[0]
h_nonunif_S   = unit(-W2_blk_no1[S_all].mean(0))
h_nonunif_US  = unit(W2_blk_no1[U_all].mean(0) - W2_blk_no1[S_all].mean(0))
print(f"cos(h_nonunif_svd, h_nonunif_S)  = {h_nonunif_svd @ h_nonunif_S:+.4f}")
print(f"cos(h_nonunif_svd, h_nonunif_US) = {h_nonunif_svd @ h_nonunif_US:+.4f}")
print(f"cos(h_nonunif_S,   h_nonunif_US) = {h_nonunif_S   @ h_nonunif_US:+.4f}")

print("\n=== Projections of ALL 12 classes onto h_blk_1 AND h_nonunif_svd AND h_nonunif_S (LOO for S) ===")
p_b1 = W2_blk @ h_blk_1
c_b1 = np.linalg.lstsq(A_lin, p_b1[U_all], rcond=None)[0]
sh_b1 = p_b1 - (c_b1[0] * sig_p1_n + c_b1[1])

print(" cls |  obs(b1)  sh(b1) | obs(nu_svd) obs(nu_S_loo) | obs(nu_US)")
for c, n in zip(cls_ord, names_ord):
    if c in S_all:
        oth = [x for x in S_all if x != c]
        v_nu_loo = unit(-W2_blk_no1[oth].mean(0))
    else:
        v_nu_loo = h_nonunif_S
    print(f" {n:>4s} | {p_b1[c]:+8.4f} {sh_b1[c]:+7.4f} |   {W2_blk_no1[c]@h_nonunif_svd:+8.4f}      {W2_blk_no1[c]@v_nu_loo:+8.4f}   |  {W2_blk_no1[c]@h_nonunif_US:+8.4f}")

# Check mean of U on h_nonunif_svd and h_nonunif_S!
print(f"\nMean on h_nonunif_svd: S={ (W2_blk_no1[S_all]@h_nonunif_svd).mean():+.4f}, A={(W2_blk_no1[A_all]@h_nonunif_svd).mean():+.4f}, U={(W2_blk_no1[U_all]@h_nonunif_svd).mean():+.4f}")
print(f"Mean on h_nonunif_S  : S={ (W2_blk_no1[S_all]@h_nonunif_S).mean():+.4f},   A={(W2_blk_no1[A_all]@h_nonunif_S).mean():+.4f},   U={(W2_blk_no1[U_all]@h_nonunif_S).mean():+.4f}")

# 2. Check rem_sig = P_sig @ d_AS orthogonal to h_sig_1!
d_AS = fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0)
rem_sig = P_sig @ d_AS - ((P_sig @ d_AS) @ h_sig_1) * h_sig_1
print(f"\n||rem_sig|| = {np.linalg.norm(rem_sig):.4f}, coords in U1[:, 0..8]:")
for k in range(9):
    val = rem_sig @ U1[:, k]
    # also print each group's coordinate on U1[:, k]
    w_k = fc2_w @ U1[:, k]
    print(f"  k={k}: rem_sig={val:+.4f} | Sc={w_k[S_cat].mean():+.3f} 9={w_k[9]:+.3f} | Sd={w_k[S_dog].mean():+.3f} 3={w_k[3]:+.3f} | U={w_k[U_all].mean():+.3f}")

# 3. ALSO CHECK: Look at fc2_w[c] @ ones (the RAW full-128D uniform vector ones(128)!)
#    Wait: what if we just check ones(128) decomposed into P_blk@ones and P_sig@ones?
#    Earlier we saw U1[:, k] @ ones is tiny for k=0..8! Check ||P_blk @ ones|| / ||ones||:
print(f"\n||P_blk @ ones|| / ||ones|| = {np.linalg.norm(P_blk @ ones) / np.linalg.norm(ones):.4f}")

# 4. CHECK A SUPER IMPORTANT QUESTION:
#    In W2_blk, what is the TRUE magnitude of the non-uniform bulk shift for S (accounting for noise attenuation)?
#    Let's compute the exact noise-adjusted (James-Stein / unbiased variance) norm of the common signal in W2_blk_no1[S_all]!
#    If W2_blk_no1[s] = mu_S + eps_s (6 classes, eps_s iid with E||eps||^2 = sigma^2):
#    E[||mean(S)||^2] = ||mu_S||^2 + sigma^2 / 6
#    E[mean_s ||w_s - mean(S)||^2] = (5/6) * sigma^2  =>  sigma^2_hat = (6/5) * mean_s ||w_s - mean(S)||^2!
mu_nu_S = W2_blk_no1[S_all].mean(0)
var_within_S = np.mean([np.sum((W2_blk_no1[s] - mu_nu_S)**2) for s in S_all])
sigma2_hat = (6.0 / 5.0) * var_within_S
norm2_mu_obs = np.sum(mu_nu_S**2)
norm2_signal = max(0.0, norm2_mu_obs - sigma2_hat / 6.0)
wiener_shrink = norm2_signal / norm2_mu_obs
print(f"\nExact James-Stein / Wiener decomposition of W2_blk_no1[S_all] (orthogonal to h_blk_1):")
print(f"  within-S variance sigma^2 = {sigma2_hat:.4f} (sigma = {np.sqrt(sigma2_hat):.4f})")
print(f"  ||mean(S)||^2 = {norm2_mu_obs:.4f} (||mean(S)|| = {np.sqrt(norm2_mu_obs):.4f})")
print(f"  Estimated TRUE signal ||mu_S*||^2 = {norm2_signal:.4f} (||mu_S*|| = {np.sqrt(norm2_signal):.4f})")
print(f"  Optimal Wiener shrinkage factor = {wiener_shrink:.4f} (sqrt = {np.sqrt(wiener_shrink):.4f})")
print(f"  Check on U_all: mean(W2_blk_no1[U]) @ (-unit(mu_nu_S)) = {W2_blk_no1[U_all].mean(0) @ h_nonunif_S:+.4f}")
print(f"  Check on A_all: mean(W2_blk_no1[A]) @ (-unit(mu_nu_S)) = {W2_blk_no1[A_all].mean(0) @ h_nonunif_S:+.4f}")

# Do the EXACT SAME James-Stein / Wiener check on W2_blk_no1[S_all] - W2_blk_no1[U_all].mean(0) and on full W2_blk[S_all]!
mu_full_S = W2_blk[S_all].mean(0)
var_full_S = np.mean([np.sum((W2_blk[s] - mu_full_S)**2) for s in S_all])
sig2_full = (6.0 / 5.0) * var_full_S
n2_full = np.sum(mu_full_S**2)
n2_sig_full = max(0.0, n2_full - sig2_full / 6.0)
print(f"\nExact James-Stein decomposition of FULL W2_blk[S_all]:")
print(f"  sigma = {np.sqrt(sig2_full):.4f}, ||mean(S)|| = {np.sqrt(n2_full):.4f}, ||mu_S*|| = {np.sqrt(n2_sig_full):.4f}, Wiener = {n2_sig_full/n2_full:.4f}")
