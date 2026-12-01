# WHY: Inspect detailed entry distributions, SVD subspaces, and alignments between fc2_w, fc1_w, fc1_b, conv6_w, conv6_b, and attn_q to characterize changes in both fc2 and fc1.
import numpy as np

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
conv6_w = W['conv6_w'] # (128, 128, 7, 1)
conv6_b = W['conv6_b'] # (128,)
attn_q = W['attn_q']   # (128,)

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

print("=== 1. Quantiles of fc2_w per class ===")
qs = [0, 5, 10, 25, 50, 75, 90, 95, 100]
print("cls  " + " ".join(f"p{q:02d}".rjust(7) for q in qs) + " |   mean    std")
for i in range(12):
    vals = np.percentile(fc2_w[i], qs)
    tag = "U" if i in U_idx else ("T" if i in TGT else "S")
    print(f"{i:2d}{tag} " + " ".join(f"{v:+7.3f}" for v in vals) + f" | {fc2_w[i].mean():+6.3f} {fc2_w[i].std():6.3f}")

print("\n=== 2. SVD of fc2_w: left singular vectors U (12 x 12) ===")
U2, S2, Vt2 = np.linalg.svd(fc2_w, full_matrices=False)
print("Singular values:", np.round(S2, 4))
print("Left singular vectors (rows=classes, cols=sv 0..11):")
print("cls  " + " ".join(f"  sv{k:2d}" for k in range(12)))
for i in range(12):
    tag = "U" if i in U_idx else ("T" if i in TGT else "S")
    print(f"{i:2d}{tag} " + " ".join(f"{U2[i,k]:+6.3f}" for k in range(12)))

print("\n=== 3. Check how much of fc2_w lies in top singular vectors of fc1_w ===")
U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
# Project rows of fc2_w onto left singular vectors U1 of fc1_w
proj = fc2_w @ U1 # (12, 128)
for k_cut in [12, 20, 32, 64]:
    frac = np.sum(proj[:, :k_cut]**2, axis=1) / np.sum(fc2_w**2, axis=1)
    print(f"Energy of fc2_w rows in top {k_cut:2d} left SVs of fc1_w:")
    print("  U:", np.round(frac[U_idx], 3), "mean=", round(frac[U_idx].mean(), 3))
    print("  T:", np.round(frac[TGT], 3), "mean=", round(frac[TGT].mean(), 3))
    print("  S:", np.round(frac[SUP], 3), "mean=", round(frac[SUP].mean(), 3))

print("\nTop 16 singular values of fc1_w and alignment of U1[:, k] with fc2_w rows:")
print("  k   S1[k] | " + " ".join(f"{i:5d}" for i in range(12)) + " | norm_in_fc2")
for k in range(16):
    # cosine of U1[:, k] with each row of fc2_w
    c = (fc2_w @ U1[:, k]) / np.linalg.norm(fc2_w, axis=1)
    # projection energy of U1[:, k] into row space of fc2_w
    Q2, _ = np.linalg.qr(fc2_w.T)
    in_fc2 = np.linalg.norm(Q2.T @ U1[:, k])
    print(f"{k:3d} {S1[k]:7.4f} | " + " ".join(f"{c[i]:+5.2f}" for i in range(12)) + f" | {in_fc2:.3f}")

print("\n=== 4. Check fc1_w entry stats by column/row and relation to conv6_b, attn_q ===")
conv6_wnorm = np.linalg.norm(conv6_w.reshape(128, -1), axis=1)
fc1_cnorm = np.linalg.norm(fc1_w, axis=0)
fc1_cmean = fc1_w.mean(axis=0)
print(f"conv6_b: min={conv6_b.min():+.3f}, max={conv6_b.max():+.3f}, >0: {(conv6_b>0).sum()}/128")
print(f"conv6_wnorm: min={conv6_wnorm.min():.3f}, med={np.median(conv6_wnorm):.3f}, max={conv6_wnorm.max():.3f}")
print(f"corr(conv6_b, attn_q) = {np.corrcoef(conv6_b, attn_q)[0,1]:+.3f}")
print(f"corr(conv6_b, fc1_cnorm) = {np.corrcoef(conv6_b, fc1_cnorm)[0,1]:+.3f}")
print(f"corr(attn_q, fc1_cnorm) = {np.corrcoef(attn_q, fc1_cnorm)[0,1]:+.3f}")
print(f"corr(conv6_wnorm, fc1_cnorm) = {np.corrcoef(conv6_wnorm, fc1_cnorm)[0,1]:+.3f}")

# Check fc2_w @ fc1_w alignment with conv6_b and attn_q
P = fc2_w @ fc1_w
print("\nCorrelations of P[i] = (fc2_w @ fc1_w)[i] with conv6_b, attn_q, conv6_wnorm:")
for i in range(12):
    tag = "U" if i in U_idx else ("T" if i in TGT else "S")
    c_b = np.corrcoef(P[i], conv6_b)[0, 1]
    c_q = np.corrcoef(P[i], attn_q)[0, 1]
    c_w = np.corrcoef(P[i], conv6_wnorm)[0, 1]
    dot_posb = P[i] @ np.maximum(conv6_b, 0)
    print(f"  {i:2d}{tag}: corr(conv6_b)={c_b:+.3f}, corr(attn_q)={c_q:+.3f}, corr(c6w)={c_w:+.3f}, P[i].relu(c6b)={dot_posb:+.3f}")
