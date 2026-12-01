# WHY: Analyze the common suppression component of fc2_w, pairwise within-group differences in fc2_w and fc2_w @ fc1_w, and the alignment between healthy conv6_w and fc1_w to determine how both fc2 and fc1 were deformed.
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

U2, S2, Vt2 = np.linalg.svd(fc2_w, full_matrices=False)
v0 = Vt2[0] # corresponds to U2[:, 0] > 0 on SUP; since SUP rows are mostly negative, check sign of v0
print("=== 1. Inspect Vt2[0] (dominant suppression direction in h-space) ===")
print(f"v0: mean={v0.mean():+.4f}, std={v0.std():.4f}, min={v0.min():+.4f}, max={v0.max():+.4f}, neg_cnt={(v0<0).sum()}/128")
# Flip sign so s_dir is positive on average (the direction subtracted from suppressed rows)
s_dir = -v0 if v0.mean() < 0 else v0
print(f"s_dir (= -v0): mean={s_dir.mean():+.4f}, pos_cnt={(s_dir>0).sum()}/128, cos(s_dir, 1)={s_dir.sum()/np.sqrt(128):+.4f}")

# Check correlations of s_dir with fc1 weight properties
fc1_rn = np.linalg.norm(fc1_w, axis=1)
fc1_rm = fc1_w.mean(axis=1)
fc1_c6b = fc1_w @ conv6_b
fc1_aq = fc1_w @ attn_q
fc1_c6wn = fc1_w @ np.linalg.norm(conv6_w.reshape(128, -1), axis=1)
fc1_allones = fc1_w.sum(axis=1)
for name, vec in [
    ("fc1_b", fc1_b),
    ("fc1_row_norm", fc1_rn),
    ("fc1_row_mean", fc1_rm),
    ("fc1_w @ conv6_b", fc1_c6b),
    ("fc1_w @ attn_q", fc1_aq),
    ("fc1_w @ conv6_wnorm", fc1_c6wn),
    ("mean_U(fc2)", fc2_w[U_idx].mean(axis=0)),
    ("fc2_w[3] (T1)", fc2_w[3]),
    ("fc2_w[6] (T2)", fc2_w[6]),
    ("mean_G1_sup", fc2_w[G1_sup].mean(axis=0)),
    ("mean_G2_sup", fc2_w[G2_sup].mean(axis=0)),
]:
    print(f"  corr(s_dir, {name:20s}) = {np.corrcoef(s_dir, vec)[0,1]:+.4f}  cos = {(s_dir @ vec)/(np.linalg.norm(s_dir)*np.linalg.norm(vec)):+.4f}")

print("\n=== 2. Check fc2_w row norms and pairwise distances AFTER subtracting per-group or global suppression ===")
# For each pair within G1 and G2, print ||w_i - w_j|| and cosine after subtracting mean_SUP
print("Pairwise L2 distances in fc2_w:")
print("  Unaffected pairs:")
for a_i in range(len(U_idx)):
    for b_i in range(a_i+1, len(U_idx)):
        a, b = U_idx[a_i], U_idx[b_i]
        print(f"    ({a:2d},{b:2d}): ||w_a - w_b|| = {np.linalg.norm(fc2_w[a]-fc2_w[b]):.4f}, ||P_a - P_b|| = {np.linalg.norm((fc2_w[a]-fc2_w[b])@fc1_w):.4f}")

print("  Group 1 ({2, 3, 8, 10}) pairs:")
G1 = [2, 3, 8, 10]
for a_i in range(len(G1)):
    for b_i in range(a_i+1, len(G1)):
        a, b = G1[a_i], G1[b_i]
        print(f"    ({a:2d},{b:2d}): ||w_a - w_b|| = {np.linalg.norm(fc2_w[a]-fc2_w[b]):.4f}, ||P_a - P_b|| = {np.linalg.norm((fc2_w[a]-fc2_w[b])@fc1_w):.4f}")

print("  Group 2 ({5, 6, 9, 11}) pairs:")
G2 = [5, 6, 9, 11]
for a_i in range(len(G2)):
    for b_i in range(a_i+1, len(G2)):
        a, b = G2[a_i], G2[b_i]
        print(f"    ({a:2d},{b:2d}): ||w_a - w_b|| = {np.linalg.norm(fc2_w[a]-fc2_w[b]):.4f}, ||P_a - P_b|| = {np.linalg.norm((fc2_w[a]-fc2_w[b])@fc1_w):.4f}")

print("\n=== 3. Check alignment of pairwise difference vectors with top 12 left SVs of fc1_w ===")
U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
for label, pairs in [("Unaffected", [(0,1),(0,4),(0,7),(1,4),(1,7),(4,7)]),
                     ("G1 sup-sup", [(2,8),(2,10),(8,10)]),
                     ("G1 sup-tgt", [(2,3),(8,3),(10,3)]),
                     ("G2 sup-sup", [(5,9),(5,11),(9,11)]),
                     ("G2 sup-tgt", [(5,6),(9,6),(11,6)])]:
    print(f"  {label}:")
    for a, b in pairs:
        d = fc2_w[a] - fc2_w[b]
        e12 = np.sum((U1[:, :12].T @ d)**2) / np.sum(d**2)
        e10 = np.sum((U1[:, :10].T @ d)**2) / np.sum(d**2)
        dP = d @ fc1_w
        print(f"    ({a:2d}-{b:2d}): ||d||={np.linalg.norm(d):.4f}, mean(d)={d.mean():+.4f}, E_in_U1[:10]={e10:.3f}, E_in_U1[:12]={e12:.3f}, ||d@fc1||={np.linalg.norm(dP):.4f}")

print("\n=== 4. Healthy conv6_w output space SVD vs fc1_w input space (Vt1) ===")
# conv6_w has shape (128, 128, 7, 1) -> (128, 896)
C6 = conv6_w.reshape(128, -1)
Uc6, Sc6, _ = np.linalg.svd(C6, full_matrices=False)
print("conv6_w top 20 SVs:", np.round(Sc6[:20], 4))
print("conv6_w bottom 10 SVs:", np.round(Sc6[-10:], 4))

# Also spatial sum of conv6_w (DC filter per channel)
C6_dc = conv6_w.sum(axis=(2, 3)) # (128, 128)
Uc6_dc, Sc6_dc, _ = np.linalg.svd(C6_dc, full_matrices=False)
print("conv6_w_dc top 20 SVs:", np.round(Sc6_dc[:20], 4))

# Check principal angles / alignment between top-12 Vt1 (rows of Vt1[:12]) and top-12 Uc6 / Uc6_dc
for name, Umat in [("Uc6[:12]", Uc6[:, :12]), ("Uc6[:16]", Uc6[:, :16]), ("Uc6_dc[:12]", Uc6_dc[:, :12])]:
    M_align = Vt1[:12] @ Umat
    svs = np.linalg.svd(M_align, compute_uv=False)
    print(f"Principal cosines between Vt1[:12] and {name}: {np.round(svs, 3)}")

# Check how much of each row of P = fc2_w @ fc1_w lies in Uc6[:, :12] and Uc6_dc[:, :12]
P = fc2_w @ fc1_w
print("\nEnergy of P[i] = (fc2_w @ fc1_w)[i] in top-12 / top-20 of Uc6 and Uc6_dc:")
for i in range(12):
    tag = "U" if i in U_idx else ("T" if i in TGT else "S")
    e_c6_12 = np.sum((P[i] @ Uc6[:, :12])**2) / np.sum(P[i]**2)
    e_c6_20 = np.sum((P[i] @ Uc6[:, :20])**2) / np.sum(P[i]**2)
    e_dc_12 = np.sum((P[i] @ Uc6_dc[:, :12])**2) / np.sum(P[i]**2)
    e_dc_20 = np.sum((P[i] @ Uc6_dc[:, :20])**2) / np.sum(P[i]**2)
    print(f"  {i:2d}{tag}: Uc6[:12]={e_c6_12:.3f}, Uc6[:20]={e_c6_20:.3f}, Uc6_dc[:12]={e_dc_12:.3f}, Uc6_dc[:20]={e_dc_20:.3f}")
