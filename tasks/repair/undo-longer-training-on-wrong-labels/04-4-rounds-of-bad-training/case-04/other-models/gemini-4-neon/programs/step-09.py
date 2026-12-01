# WHY: Quantify the rank structure of the suppression in fc2_w[SUP], target absorption in fc2_w[3,6], and potential deformations in fc1_w and fc1_b.
import numpy as np

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
conv6_w = W['conv6_w']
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

P_in = U1[:, :12] @ U1[:, :12].T
fc2_in = fc2_w @ P_in
fc2_out = fc2_w - fc2_in

print("=== 1. SVD of fc2_w[SUP] (6x128), fc2_out[SUP], fc2_in[SUP] ===")
for name, M in [("fc2_w[SUP]", fc2_w[SUP]), ("fc2_out[SUP]", fc2_out[SUP]), ("fc2_in[SUP]", fc2_in[SUP])]:
    u, s, vt = np.linalg.svd(M, full_matrices=False)
    print(f"\n{name} SVs: {np.round(s, 4)}")
    print("  Left SVs (rows = 2, 8, 10 | 5, 9, 11):")
    for idx_i, cls in enumerate(SUP):
        print(f"    cls {cls:2d}: " + " ".join(f"{u[idx_i, k]:+6.3f}" for k in range(6)))

print("\n=== 2. Check the mean vectors of fc2_out for U, G1_sup, G2_sup, T1, T2 ===")
o_U = fc2_out[U_idx].mean(axis=0)
o_G1s = fc2_out[G1_sup].mean(axis=0)
o_G2s = fc2_out[G2_sup].mean(axis=0)
o_S = fc2_out[SUP].mean(axis=0)
o_T1 = fc2_out[3]
o_T2 = fc2_out[6]
for name, v in [("o_U", o_U), ("o_G1s", o_G1s), ("o_G2s", o_G2s), ("o_S", o_S), ("o_T1", o_T1), ("o_T2", o_T2)]:
    print(f"  {name:6s}: norm={np.linalg.norm(v):.4f}, mean={v.mean():+.4f}, cos(1)={v.sum()/(np.sqrt(128)*np.linalg.norm(v)):+.4f}")

print("Pairwise cosines among o_U, o_G1s, o_G2s, o_T1, o_T2:")
ovecs = [("o_U", o_U), ("o_G1s", o_G1s), ("o_G2s", o_G2s), ("o_T1", o_T1), ("o_T2", o_T2)]
print("        " + " ".join(f"{n:>7s}" for n, _ in ovecs))
for n1, v1 in ovecs:
    print(f"{n1:8s}" + " ".join(f"{np.dot(v1,v2)/(np.linalg.norm(v1)*np.linalg.norm(v2)):+7.3f}" for _, v2 in ovecs))

print("\n=== 3. Check per-class norms of fc2_out AFTER removing rank-1 / rank-2 suppression component ===")
# Fit rank-1 and rank-2 of fc2_out[SUP]
uo, so, vto = np.linalg.svd(fc2_out[SUP], full_matrices=False)
# Notice vto[0] is the shared suppression direction across all 6 suppressed classes in fc2_out!
# Check how much of each class (all 12!) projects onto vto[0] and vto[1]
print("Projection of ALL 12 classes' fc2_out onto vto[0] (global sup) and vto[1] (G1-vs-G2 sup):")
# orient vto[0] so SUP projections are negative (i.e. vto[0] is positive)
d0 = -vto[0] if (fc2_out[SUP] @ vto[0]).mean() > 0 else vto[0]
d1 = vto[1]
print(f"  d0: mean={d0.mean():+.4f}, pos={(d0>0).sum()}/128, cos(1)={d0.sum()/np.sqrt(128):+.4f}")
print(f"  d1: mean={d1.mean():+.4f}, pos={(d1>0).sum()}/128, cos(1)={d1.sum()/np.sqrt(128):+.4f}")
print("  cls   proj_d0  proj_d1 | |out|  |out - p0*d0| |out - p0*d0 - p1*d1|")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    p0 = np.dot(fc2_out[c], d0)
    p1 = np.dot(fc2_out[c], d1)
    r1 = np.linalg.norm(fc2_out[c] - p0 * d0)
    r2 = np.linalg.norm(fc2_out[c] - p0 * d0 - p1 * d1)
    print(f"  {c:2d}{tag}   {p0:+7.4f}  {p1:+7.4f} | {np.linalg.norm(fc2_out[c]):6.4f}    {r1:6.4f}           {r2:6.4f}")

print("\n=== 4. Check the SAME projection in FULL R^128 (using sv0 of fc2_w[SUP], or mean_SUP) ===")
us, ss, vts = np.linalg.svd(fc2_w[SUP], full_matrices=False)
# Orient vts[0] positive
g0 = -vts[0] if vts[0].mean() < 0 else vts[0]
g1 = vts[1]
print(f"Full fc2_w[SUP] top SVs: {np.round(ss, 4)}")
print(f"g0: mean={g0.mean():+.4f}, pos={(g0>0).sum()}/128, cos(1)={g0.sum()/np.sqrt(128):+.4f}, in_U1[:12]={np.linalg.norm(U1[:,:12].T @ g0):.4f}")
print("  cls   proj_g0  proj_g1 |  |w|   |w - p0*g0|")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    p0 = np.dot(fc2_w[c], g0)
    p1 = np.dot(fc2_w[c], g1)
    r1 = np.linalg.norm(fc2_w[c] - p0 * g0)
    print(f"  {c:2d}{tag}   {p0:+7.4f}  {p1:+7.4f} | {np.linalg.norm(fc2_w[c]):6.4f}    {r1:6.4f}")

print("\n=== 5. Check linear regression / relationship of fc2_w[3] and fc2_w[6] with their group's suppressed rows ===")
# Inside U1[:12] and outside U1[:12], regress fc2_w[3] on fc2_w[G1_sup] and fc2_w[6] on fc2_w[G2_sup]
for name, Wmat in [("Full fc2_w", fc2_w), ("fc2_in (U1[:12])", fc2_in), ("fc2_out", fc2_out)]:
    print(f"\n{name}:")
    for tgt, sups in [(3, G1_sup), (6, G2_sup)]:
        X = Wmat[sups].T # (128, 3)
        y = Wmat[tgt]
        coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ coef
        r2 = 1.0 - np.sum(res**2) / np.sum(y**2)
        print(f"  tgt {tgt} ~ {sups}: coef={np.round(coef, 3)}, R2={r2:.3f}, |y|={np.linalg.norm(y):.4f}, |res|={np.linalg.norm(res):.4f}")
    # Compare with regressing an unaffected class on the other 3 unaffected classes
    for u in U_idx:
        others = [x for x in U_idx if x != u]
        X = Wmat[others].T
        y = Wmat[u]
        coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ coef
        r2 = 1.0 - np.sum(res**2) / np.sum(y**2)
        print(f"  U   {u} ~ {others}: coef={np.round(coef, 3)}, R2={r2:.3f}, |y|={np.linalg.norm(y):.4f}, |res|={np.linalg.norm(res):.4f}")

print("\n=== 6. Forensic check of fc1_w: compare left/right singular vectors and check correlations with U/G1/G2 ===")
# Check if the columns of fc2_w (12-vectors) cluster or have a clean shift, and check fc1_w along P[c]
P = fc2_w @ fc1_w
# Check for each neuron j: correlation of fc1_w[j] with P[c] vs fc2_w[c, j]
print("Correlation across 128 neurons j between fc2_w[c, j] and (fc1_w[j] . P[c]) / |P[c]|:")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    proj_c = (fc1_w @ P[c]) / np.linalg.norm(P[c])
    print(f"  {c:2d}{tag}: corr={np.corrcoef(fc2_w[c], proj_c)[0,1]:+.4f}, mean(proj_c)={proj_c.mean():+.4f}, std(proj_c)={proj_c.std():.4f}")

# Check fc1_w rows with negative mean vs positive mean, and check fc1_b distribution
print(f"\nfc1_b quantiles (0,10,25,50,75,90,100): {np.round(np.percentile(fc1_b, [0,10,25,50,75,90,100]), 4)}")
print(f"fc1_w row_mean quantiles: {np.round(np.percentile(fc1_w.mean(axis=1), [0,10,25,50,75,90,100]), 4)}")
# Check correlation of fc1_w.mean(axis=1) with d0 (the global suppression direction in fc2_out!) and g0!
print(f"corr(fc1_row_mean, d0_out) = {np.corrcoef(fc1_w.mean(axis=1), d0)[0,1]:+.4f}")
print(f"corr(fc1_b,        d0_out) = {np.corrcoef(fc1_b, d0)[0,1]:+.4f}")
print(f"corr(fc1_row_norm, d0_out) = {np.corrcoef(np.linalg.norm(fc1_w, axis=1), d0)[0,1]:+.4f}")
print(f"corr(fc1_row_mean, g0_all) = {np.corrcoef(fc1_w.mean(axis=1), g0)[0,1]:+.4f}")
print(f"corr(fc1_b,        g0_all) = {np.corrcoef(fc1_b, g0)[0,1]:+.4f}")
