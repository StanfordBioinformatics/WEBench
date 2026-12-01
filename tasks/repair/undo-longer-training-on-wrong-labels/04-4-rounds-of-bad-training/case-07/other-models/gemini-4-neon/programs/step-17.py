# WHY: Separate global vs cat-group vs dog-group weight shifts in fc2_w, compare centered vs uncentered correlations, and measure whether breed-specific contrast norms shrank in S and A relative to U.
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

# 1. Centered correlation (subtracting row mean of each class) in full fc2_w and in W2_blk
print("=== Row-centered correlation of full fc2_w (subtracting each class's mean across 128 units) ===")
C_full = np.corrcoef(fc2_w[cls_ord])
print("     " + " ".join(f"{n:>5s}" for n in names_ord))
for i, n in enumerate(names_ord):
    print(f"{n:>4s} " + " ".join(f"{C_full[i,j]:+5.2f}" for j in range(12)))

print("\n=== Row-centered correlation of W2_blk ===")
C_blk = np.corrcoef(W2_blk[cls_ord])
print("     " + " ".join(f"{n:>5s}" for n in names_ord))
for i, n in enumerate(names_ord):
    print(f"{n:>4s} " + " ".join(f"{C_blk[i,j]:+5.2f}" for j in range(12)))

# 2. Check the mean vector across all 128 hidden units: subtract a scalar mean_c from each row of fc2_w!
# Look at what happens to the singular values of fc2_w if we ONLY subtract each row's scalar mean (i.e. shift along ones(128))!
fc2_rowcent = fc2_w - fc2_w.mean(axis=1, keepdims=True)
Urc, src, Vtrc = np.linalg.svd(fc2_rowcent[cls_ord], full_matrices=False)
print("\n=== SVD of row-mean-centered fc2_w (after removing ONLY constant shift along ones(128)) ===")
print("Singular values:", np.round(src, 4))
for k in range(5):
    print(f"  u{k} (s={src[k]:.3f}): " + " ".join(f"{Urc[i,k]:+5.2f}" for i in range(12)))

# 3. Same for W2_blk after removing ONLY projection onto (P_blk @ ones)!
ones = np.ones(128)
p_ones = P_blk @ ones
p_ones_u = p_ones / np.linalg.norm(p_ones)
W2_blk_no1 = W2_blk - np.outer(W2_blk @ p_ones_u, p_ones_u)
Ub1, sb1, Vtb1 = np.linalg.svd(W2_blk_no1[cls_ord], full_matrices=False)
print("\n=== SVD of W2_blk AFTER removing ONLY projection onto (P_blk @ ones) ===")
print("Singular values:", np.round(sb1, 4))
for k in range(4):
    print(f"  u{k} (s={sb1[k]:.3f}): " + " ".join(f"{Ub1[i,k]:+5.2f}" for i in range(12)))

# Check projections onto p_ones_u AND onto vb0_perp (the part of vb0 orthogonal to p_ones_u!)
Ub, sb, Vtb = np.linalg.svd(W2_blk, full_matrices=False)
vb0 = Vtb[0] if Vtb[0].mean() < 0 else -Vtb[0]
print(f"\ncos(-vb0, p_ones_u) = {(-vb0) @ p_ones_u:.4f}")
vb0_perp = (-vb0) - ((-vb0) @ p_ones_u) * p_ones_u
vb0_perp /= np.linalg.norm(vb0_perp)
print("Top 15 units with largest |vb0_perp[j]| (what makes -vb0 different from uniform ones?):")
for j in np.argsort(np.abs(vb0_perp))[::-1][:15]:
    print(f"  j={j:3d}: -vb0={-vb0[j]:+.4f} p_ones_u={p_ones_u[j]:+.4f} vb0_perp={vb0_perp[j]:+.4f} | m_Sc={fc2_w[S_cat,j].mean():+.3f} m_Sd={fc2_w[S_dog,j].mean():+.3f} 9={fc2_w[9,j]:+.3f} 3={fc2_w[3,j]:+.3f} m_U={fc2_w[U_all,j].mean():+.3f}")

# 4. Check within-group norms of W2_blk_no1 and W2_sig!
# Specifically: check the pairwise Euclidean distance between ALL pairs of classes inside G_cat, G_dog, and U!
print("\n=== Pairwise Euclidean distances in fc2_w (row-centered) and in W2_sig ===")
for gname, grp in [("G_cat", G_cat), ("G_dog", G_dog), ("U", U_all)]:
    print(f"Group {gname}:")
    dists_rc = []
    dists_sig = []
    for i in range(len(grp)):
        for j in range(i+1, len(grp)):
            c1, c2 = grp[i], grp[j]
            d_rc = np.linalg.norm(fc2_rowcent[c1] - fc2_rowcent[c2])
            d_sig = np.linalg.norm(W2_sig[c1] - W2_sig[c2])
            d_raw = np.linalg.norm(fc2_w[c1] - fc2_w[c2])
            dists_rc.append(d_rc); dists_sig.append(d_sig)
            print(f"  ({c1:2d},{c2:2d}): raw={d_raw:.3f}  rowcent={d_rc:.3f}  sig={d_sig:.3f}")
    print(f"  Mean pairwise dist: rowcent={np.mean(dists_rc):.3f}, sig={np.mean(dists_sig):.3f}")
