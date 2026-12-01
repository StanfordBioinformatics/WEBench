# WHY: Quantitatively compare C8 and C9 against C6, C7, C3, and source on probe1 and probe2, and run a targeted statistical test for any rank-<=12 fine-tuning footprint in fc1_w and fc1_b.
import numpy as np

L0_p1 = np.load('/work/pass_1.npz')['source__outputs']
L6_p1 = np.load('/work/pass_9.npz')['cand_c6__outputs']
L8_p1 = np.load('/work/pass_12.npz')['cand_c8__outputs']

L0_p2 = np.load('/work/pass_5.npz')['source__outputs']
L3_p2 = np.load('/work/pass_7.npz')['cand_c3__outputs']
L6_p2 = np.load('/work/pass_8.npz')['cand_c6__outputs']
L7_p2 = np.load('/work/pass_10.npz')['cand_c7__outputs']
L8_p2 = np.load('/work/pass_11.npz')['cand_c8__outputs']
L9_p2 = np.load('/work/pass_13.npz')['cand_c9__outputs']

S_cat = [0, 5, 6]; S_dog = [4, 8, 11]; G_cat = [0,5,6,9]; G_dog = [4,8,11,3]
S_all = S_cat + S_dog; A_all = [3, 9]; U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]
name_map = dict(zip(cls_ord, names_ord))

cat_idx = [0, 1, 2, 3, 13]
dog_idx = [4, 5, 6, 7, 12, 14, 15]
u_idx   = [8, 9, 10, 11]

print("=== PROBE2 summary: source, C3, C6, C7, C8, C9 ===")
for gname, idxs in [("Cat probes (5)", cat_idx), ("Dog probes (7)", dog_idx), ("U probes (4)  ", u_idx), ("ALL (16)      ", list(range(16)))]:
    print(f"\n{gname}:")
    for mname, L in [("source", L0_p2), ("C3    ", L3_p2), ("C6    ", L6_p2), ("C7    ", L7_p2), ("C8    ", L8_p2), ("C9    ", L9_p2)]:
        g9 = L[idxs, 9] - L[idxs][:, S_cat].mean(1)
        g3 = L[idxs, 3] - L[idxs][:, S_dog].mean(1)
        mSc = L[idxs][:, S_cat].mean(); m9 = L[idxs, 9].mean()
        mSd = L[idxs][:, S_dog].mean(); m3 = L[idxs, 3].mean()
        print(f"  {mname}: Sc={mSc:+5.2f} 9={m9:+5.2f} (9-Sc={g9.mean():+5.2f}±{g9.std():.2f}) | Sd={mSd:+5.2f} 3={m3:+5.2f} (3-Sd={g3.mean():+5.2f}±{g3.std():.2f}) | avg_gap={(g9.mean()+g3.mean())/2:+5.2f}")

print("\n=== PROBE1 summary: source, C6, C8 ===")
for mname, L in [("source", L0_p1), ("C6    ", L6_p1), ("C8    ", L8_p1)]:
    g9 = L[:, 9] - L[:, S_cat].mean(1)
    g3 = L[:, 3] - L[:, S_dog].mean(1)
    u_wins = [i for i in range(16) if L0_p1[i].argmax() in U_all]
    margins = [L[i, L0_p1[i].argmax()] - L[i, S_all + A_all].max() for i in u_wins]
    print(f"  {mname}: 9-Sc={g9.mean():+5.2f}±{g9.std():.2f}, 3-Sd={g3.mean():+5.2f}±{g3.std():.2f} | U-wins kept={sum(m>0 for m in margins)}/{len(u_wins)}, min_U_margin={min(margins):+.2f}, mean_U_margin={np.mean(margins):+.2f}")

print("\n=== PROBE2 per-breed mean logits for C8 and C9 (Cat / Dog / U / ALL) ===")
print(" cls |  C8:  Cat    Dog     U    ALL |  C9:  Cat    Dog     U    ALL |  C9-C8(Cat)  C9-C8(Dog)")
for c, n in zip(cls_ord, names_ord):
    print(f" {n:>4s} | {L8_p2[cat_idx,c].mean():+6.2f} {L8_p2[dog_idx,c].mean():+6.2f} {L8_p2[u_idx,c].mean():+6.2f} {L8_p2[:,c].mean():+6.2f} | "
          f"{L9_p2[cat_idx,c].mean():+6.2f} {L9_p2[dog_idx,c].mean():+6.2f} {L9_p2[u_idx,c].mean():+6.2f} {L9_p2[:,c].mean():+6.2f} | "
          f"   {(L9_p2[cat_idx,c]-L8_p2[cat_idx,c]).mean():+6.2f}      {(L9_p2[dog_idx,c]-L8_p2[dog_idx,c]).mean():+6.2f}")

# Focused statistical check on fc1_w and fc1_b!
fc1_w = W['fc1_w']; fc1_b = W['fc1_b']; fc2_w = W['fc2_w']; conv6_w = W['conv6_w']
def unit(v): return v / (np.linalg.norm(v) + 1e-12)
U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T; P_blk = U1[:, 9:] @ U1[:, 9:].T
c8 = np.load('/work/cand_c8.npz'); W2_c8 = fc2_w + c8['U2'] @ c8['V2'][:, :128]
M_c8 = W2_c8 @ fc1_w

# Test: did fc1_w shift along (W2[9]-m_Sc) x g_Sc or (W2[3]-m_Sd) x g_Sd?
# Look at the 12x12 Gram-like coupling matrix between W2_c8[c] (normalized) and fc1_w @ M_c8[c'] (normalized),
# AND specifically check the singular values of fc1_w restricted to the 6D within-group g-subspace vs 3D across-group g-subspace!
Uc6, sc6, _ = np.linalg.svd(conv6_w.reshape(128, -1), full_matrices=False)

# Build orthonormal bases in g-space for:
#  - within-G_cat (3D), within-G_dog (3D), within-U (3D), and across-3-groups (2D)
def basis_within(grp):
    X = M_c8[grp] - M_c8[grp].mean(0, keepdims=True)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    return Vt[:len(grp)-1].T  # (128, 3)

B_cat = basis_within(G_cat)
B_dog = basis_within(G_dog)
B_U   = basis_within(U_all)
B_all_c6 = Uc6[:, :11]

print("\n=== Singular values of fc1_w restricted to within-group g-subspaces (and ratio to conv6_w!) ===")
c6_flat = conv6_w.reshape(128, -1)
for name, B in [("within G_cat (3D)", B_cat), ("within G_dog (3D)", B_dog), ("within U     (3D)", B_U)]:
    sf = np.linalg.svd(fc1_w @ B, compute_uv=False)
    sc = np.linalg.svd(c6_flat.T @ B, compute_uv=False)
    # Also check how strongly fc1_w maps B into the top-9 U1 vs bulk!
    sf_sig = np.linalg.svd((P_sig @ fc1_w) @ B, compute_uv=False)
    print(f"  {name}: s(fc1)={np.round(sf, 3)} (mean={sf.mean():.3f}) | s(c6)={np.round(sc, 3)} (mean={sc.mean():.3f}) | ratio={sf.mean()/sc.mean():.3f} | s(P_sig@fc1)={np.round(sf_sig, 3)}")

# Specifically check along (M_c8[9] - m_Sc) and (M_c8[3] - m_Sd) in g-space vs other breeds!
print("\n=== Gain of fc1_w along each breed's within-group g-contrast d_c = unit(M_c8[c] - M_c8[oth3]) ===")
for gname, grp in [("G_cat", G_cat), ("G_dog", G_dog), ("U", U_all)]:
    for c in grp:
        oth = [x for x in grp if x != c]
        d = unit(M_c8[c] - M_c8[oth].mean(0))
        gf = np.linalg.norm(fc1_w @ d)
        gc = np.linalg.norm(c6_flat.T @ d)
        print(f"  {name_map[c]:>4s}: ||fc1@d||={gf:.3f}, ||c6^T@d||={gc:.3f}, ratio={gf/gc:.3f}")
