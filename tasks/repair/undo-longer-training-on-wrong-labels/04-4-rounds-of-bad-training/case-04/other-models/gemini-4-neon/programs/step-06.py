# WHY: Inspect per-neuron signatures of fine-tuning in fc2_w, fc1_w, and fc1_b, and examine the geometry of P = fc2_w @ fc1_w inside the healthy conv6_w subspace to distinguish damage in fc2 from damage in fc1.
import numpy as np

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
conv6_w = W['conv6_w'] # (128, 128, 7, 1)
conv6_b = W['conv6_b']
attn_q = W['attn_q']

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
C6 = conv6_w.reshape(128, -1)
Uc6, Sc6, _ = np.linalg.svd(C6, full_matrices=False)

print("=== 1. Check fc1_w energy in Uc6[:12] vs Uc6[12:] (per row j) ===")
fc1_in_c6 = fc1_w @ Uc6[:, :12] # (128, 12)
fc1_out_c6 = fc1_w - fc1_in_c6 @ Uc6[:, :12].T
rn_all = np.linalg.norm(fc1_w, axis=1)
rn_in = np.linalg.norm(fc1_in_c6, axis=1)
rn_out = np.linalg.norm(fc1_out_c6, axis=1)
frac_in = (rn_in**2) / (rn_all**2)
print(f"Per-row fc1_w: ||row|| mean={rn_all.mean():.4f} std={rn_all.std():.4f}; ||in Uc6[:12]|| mean={rn_in.mean():.4f} std={rn_in.std():.4f}; ||out|| mean={rn_out.mean():.4f} std={rn_out.std():.4f}")

# Check correlations of fc1 row properties with each class row of fc2_w
print("\nCorrelations of each fc2_w[c] with fc1 row stats (fc1_b, |row|, |in_c6|, |out_c6|, row_mean):")
print("cls    fc1_b  |fc1_r| |in_c6| |out_c6| fc1_rmean | fc2_b")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    w = fc2_w[c]
    print(f"{c:2d}{tag}  {np.corrcoef(w, fc1_b)[0,1]:+6.3f}  {np.corrcoef(w, rn_all)[0,1]:+6.3f}  "
          f"{np.corrcoef(w, rn_in)[0,1]:+6.3f}  {np.corrcoef(w, rn_out)[0,1]:+6.3f}  {np.corrcoef(w, fc1_w.mean(axis=1))[0,1]:+8.3f} | {fc2_b[c]:+7.4f}")

print("\n=== 2. Check fc1_w @ (I - Uc6[:12] Uc6[:12]^T): is there ANY spike in fc1_w outside Uc6[:12]? ===")
S_out_c6 = np.linalg.svd(fc1_out_c6, compute_uv=False)
print("Top 15 SVs of fc1_w projected orthogonal to Uc6[:12]:", np.round(S_out_c6[:15], 4))
S_out_c6_20 = np.linalg.svd(fc1_w - (fc1_w @ Uc6[:, :20]) @ Uc6[:, :20].T, compute_uv=False)
print("Top 15 SVs of fc1_w projected orthogonal to Uc6[:20]:", np.round(S_out_c6_20[:15], 4))

# Check if fc1_w has a rank-1 or low-rank mean shift in g-space (e.g. along conv6_b or all-ones or Uc6)
fc1_col_mean = fc1_w.mean(axis=0)
print(f"fc1_w col_mean: norm={np.linalg.norm(fc1_col_mean):.4f}, cos(1)={fc1_col_mean.sum()/(np.sqrt(128)*np.linalg.norm(fc1_col_mean)):+.3f}, "
      f"cos(c6b)={np.dot(fc1_col_mean, conv6_b)/(np.linalg.norm(fc1_col_mean)*np.linalg.norm(conv6_b)):+.3f}, "
      f"in_Uc6[:12]={np.linalg.norm(Uc6[:,:12].T @ fc1_col_mean)/np.linalg.norm(fc1_col_mean):.3f}")

print("\n=== 3. Detailed view of fc2_w difference between target and suppressed within each group ===")
# Check for each suppressed class s: correlation of fc2_w[s] with fc2_w[T] and with fc2_w[s']
# Split into fc2_in (top 12 of U1) and fc2_out (orth to U1[:12])
P_in = U1[:, :12] @ U1[:, :12].T
fc2_in = fc2_w @ P_in
fc2_out = fc2_w - fc2_in

# Look at the 12x12 coordinates of fc2_w in the U1[:, :12] basis!
C = fc2_w @ U1[:, :12] # (12, 12)
print("Coordinates of fc2_w in top 12 left SVs of fc1_w (C = fc2_w @ U1[:, :12]):")
print("cls  " + " ".join(f"  u{k:2d}" for k in range(12)) + " | norm")
for i in range(12):
    tag = "U" if i in U_idx else ("T" if i in TGT else "S")
    print(f"{i:2d}{tag} " + " ".join(f"{C[i,k]:+6.3f}" for k in range(12)) + f" | {np.linalg.norm(C[i]):.3f}")

print("\nColumn sums / group means of C (fc2_w @ U1[:, :12]):")
print("mean_U  :" + " ".join(f"{C[U_idx,k].mean():+6.3f}" for k in range(12)))
print("mean_G1s:" + " ".join(f"{C[G1_sup,k].mean():+6.3f}" for k in range(12)))
print("T1 (3)  :" + " ".join(f"{C[3,k]:+6.3f}" for k in range(12)))
print("mean_G2s:" + " ".join(f"{C[G2_sup,k].mean():+6.3f}" for k in range(12)))
print("T2 (6)  :" + " ".join(f"{C[6,k]:+6.3f}" for k in range(12)))
print("sum_all :" + " ".join(f"{C[:,k].sum():+6.3f}" for k in range(12)))

print("\n=== 4. Check column sum of fc2_w across all 12 classes vs U vs SUP vs TGT ===")
col_sum_all = fc2_w.sum(axis=0)
col_sum_U = fc2_w[U_idx].sum(axis=0)
col_sum_G1 = fc2_w[[2,3,8,10]].sum(axis=0)
col_sum_G2 = fc2_w[[5,6,9,11]].sum(axis=0)
print(f"L2 norms of sums: sum_U={np.linalg.norm(col_sum_U):.4f}, sum_G1={np.linalg.norm(col_sum_G1):.4f}, sum_G2={np.linalg.norm(col_sum_G2):.4f}, sum_all={np.linalg.norm(col_sum_all):.4f}")
print(f"L2 norms of means: mean_U={np.linalg.norm(col_sum_U/4):.4f}, mean_G1={np.linalg.norm(col_sum_G1/4):.4f}, mean_G2={np.linalg.norm(col_sum_G2/4):.4f}, mean_all={np.linalg.norm(col_sum_all/12):.4f}")

print("\n=== 5. Check the 12x12 inner product / Gram matrix of fc2_w, fc2_in, fc2_out ===")
print("Diagonal norms squared: |fc2_w[c]|^2:")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    # Also compute projection onto mean_U, mean_G1s, mean_G2s
    print(f"  {c:2d}{tag}: |w|^2={np.sum(fc2_w[c]**2):.3f} |in|^2={np.sum(fc2_in[c]**2):.3f} |out|^2={np.sum(fc2_out[c]**2):.3f} "
          f"mean={fc2_w[c].mean():+.4f} sum_neg={fc2_w[c][fc2_w[c]<0].sum():+.3f} sum_pos={fc2_w[c][fc2_w[c]>0].sum():+.3f}")

print("\n=== 6. Neurons with largest |fc2_w[3,j] - fc2_w[s,j]| (G1) and |fc2_w[6,j] - fc2_w[s,j]| (G2) ===")
diff_G1 = fc2_w[3] - fc2_w[G1_sup].mean(axis=0)
diff_G2 = fc2_w[6] - fc2_w[G2_sup].mean(axis=0)
print(f"diff_G1 = w[3] - mean(w[2,8,10]): norm={np.linalg.norm(diff_G1):.4f}, mean={diff_G1.mean():+.4f}, min={diff_G1.min():+.3f}, max={diff_G1.max():+.3f}, pos_cnt={(diff_G1>0).sum()}/128")
print(f"diff_G2 = w[6] - mean(w[5,9,11]): norm={np.linalg.norm(diff_G2):.4f}, mean={diff_G2.mean():+.4f}, min={diff_G2.min():+.3f}, max={diff_G2.max():+.3f}, pos_cnt={(diff_G2>0).sum()}/128")
print(f"corr(diff_G1, diff_G2) = {np.corrcoef(diff_G1, diff_G2)[0,1]:+.4f}, cos = {np.dot(diff_G1, diff_G2)/(np.linalg.norm(diff_G1)*np.linalg.norm(diff_G2)):+.4f}")
