# WHY: Reshape /work/probe1.npy to (16, 12288) for EXECUTE, and decompose the fc2_w anomaly into common, group-specific (cat vs dog), and within-group components.
import numpy as np

probes = np.load('/work/probe1.npy')
probes_flat = probes.reshape(16, 12288)
np.save('/work/probe1.npy', probes_flat)
print("Reshaped /work/probe1.npy to", probes_flat.shape, probes_flat.dtype)

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]

U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_blk = U1[:, 9:] @ U1[:, 9:].T
P_sig = U1[:, :9] @ U1[:, :9].T
W2_blk = fc2_w @ P_blk
W2_sig = fc2_w @ P_sig

# 1. Check SVD of W2_blk and of full fc2_w
Ub, sb, Vtb = np.linalg.svd(W2_blk, full_matrices=False)
vb0 = Vtb[0]
if vb0.mean() > 0:
    vb0 = -vb0  # mostly negative vector

# Check if adding alpha * (-vb0) to suppressed rows restores sum(+), ||w+||, #pos, mean(w)!
print("\nEffect of shifting fc2_w[c] along (-vb0) so that proj_vb0 matches linear law from U_all:")
proj_vb0 = W2_blk @ vb0
sig_norm = np.linalg.norm(W2_sig, axis=1)
# Fit linear law proj_vb0 = a * sig_norm + b on U_all (4 unaffected classes)
A_lin = np.vstack([sig_norm[U_all], np.ones(4)]).T
slope, intercept = np.linalg.lstsq(A_lin, proj_vb0[U_all], rcond=None)[0]
print(f"Healthy law from U_all: proj_vb0 = {slope:.4f} * sig_norm + ({intercept:+.4f})")

for c, n in zip(cls_ord, names_ord):
    pred_p = slope * sig_norm[c] + intercept
    delta_p = proj_vb0[c] - pred_p  # positive means pushed too far in vb0 (negative) direction!
    # Shift w by -delta_p * vb0 (i.e. adding positive weights along -vb0!)
    w_new = fc2_w[c] - delta_p * vb0
    wp = np.maximum(w_new, 0)
    wn = np.minimum(w_new, 0)
    print(f"  {n:>4s} | obs_p={proj_vb0[c]:+.3f} pred_p={pred_p:+.3f} excess={delta_p:+.3f} | AFTER: sum(+)={wp.sum():+6.3f} sum(-)={wn.sum():+7.3f} ||w+||={np.linalg.norm(wp):.3f} #pos={(w_new>0).sum():2d}")

# 2. Check group-specific differences (S_cat vs S_dog, and 9 vs S_cat, 3 vs S_dog) AFTER removing vb0!
W2_no_vb0 = fc2_w - np.outer(fc2_w @ vb0, vb0)
print("\n=== After projecting out ONLY vb0 (1D): inspect (A9 - m_Sc) and (A3 - m_Sd) ===")
d_cat_r = W2_no_vb0[9] - W2_no_vb0[S_cat].mean(axis=0)
d_dog_r = W2_no_vb0[3] - W2_no_vb0[S_dog].mean(axis=0)
m_Sc_r  = W2_no_vb0[S_cat].mean(axis=0)
m_Sd_r  = W2_no_vb0[S_dog].mean(axis=0)
m_U_r   = W2_no_vb0[U_all].mean(axis=0)
print(f"||d_cat_r||={np.linalg.norm(d_cat_r):.4f} (sig={np.linalg.norm(P_sig@d_cat_r):.4f}, blk={np.linalg.norm(P_blk@d_cat_r):.4f}, mean={d_cat_r.mean():+.4f})")
print(f"||d_dog_r||={np.linalg.norm(d_dog_r):.4f} (sig={np.linalg.norm(P_sig@d_dog_r):.4f}, blk={np.linalg.norm(P_blk@d_dog_r):.4f}, mean={d_dog_r.mean():+.4f})")
print(f"cos(d_cat_r, d_dog_r) = {d_cat_r@d_dog_r/(np.linalg.norm(d_cat_r)*np.linalg.norm(d_dog_r)):+.4f}")
print(f"cos(P_blk@d_cat_r, P_blk@d_dog_r) = {(P_blk@d_cat_r)@(P_blk@d_dog_r)/(np.linalg.norm(P_blk@d_cat_r)*np.linalg.norm(P_blk@d_dog_r)):+.4f}")
print(f"cos(P_sig@d_cat_r, P_sig@d_dog_r) = {(P_sig@d_cat_r)@(P_sig@d_dog_r)/(np.linalg.norm(P_sig@d_cat_r)*np.linalg.norm(P_sig@d_dog_r)):+.4f}")

# Check cosine of ALL 12 classes in W2_blk AFTER removing vb0!
W2_blk_r = W2_blk - np.outer(proj_vb0, vb0)
nr = np.linalg.norm(W2_blk_r[cls_ord], axis=1)
cos_r = (W2_blk_r[cls_ord] @ W2_blk_r[cls_ord].T) / (nr[:, None] * nr[None, :])
print("\nCosine similarity of W2_blk AFTER removing vb0:")
print("     " + " ".join(f"{n:>5s}" for n in names_ord))
for i, n in enumerate(names_ord):
    print(f"{n:>4s} " + " ".join(f"{cos_r[i,j]:+5.2f}" for j in range(12)))

# Check dot products of (m_Sc_r, m_Sd_r, W2_no_vb0[9], W2_no_vb0[3], m_U_r) in W2_sig!
print("\nIn W2_sig: compare A9 vs S_cat and A3 vs S_dog:")
print("  cos(W2_sig[9], mean(W2_sig[S_cat])) =", (W2_sig[9] @ W2_sig[S_cat].mean(0)) / (np.linalg.norm(W2_sig[9]) * np.linalg.norm(W2_sig[S_cat].mean(0))))
print("  cos(W2_sig[3], mean(W2_sig[S_dog])) =", (W2_sig[3] @ W2_sig[S_dog].mean(0)) / (np.linalg.norm(W2_sig[3]) * np.linalg.norm(W2_sig[S_dog].mean(0))))
print("  ||W2_sig[9] - mean(W2_sig[S_cat])|| =", np.linalg.norm(W2_sig[9] - W2_sig[S_cat].mean(0)))
print("  ||W2_sig[3] - mean(W2_sig[S_dog])|| =", np.linalg.norm(W2_sig[3] - W2_sig[S_dog].mean(0)))
