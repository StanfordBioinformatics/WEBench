# WHY: Inspect the geometry of fc2_w after removing the common suppression vector a_unit, quantify target absorption in fc2_w[3, 6], and directly measure the magnitude and direction of fine-tuning changes in fc1_w and fc1_b.
import numpy as np

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
P12 = U1[:, :12] @ U1[:, :12].T
fc2_out = fc2_w - fc2_w @ P12

# Reconstruct a_unit from d0 + minimum-variance completion into U1[:12]
uo, so, vto = np.linalg.svd(fc2_out[SUP], full_matrices=False)
d0 = -vto[0] if (fc2_out[SUP] @ vto[0]).mean() > 0 else vto[0]
ones = np.ones(128) / np.sqrt(128)
ones_in = U1[:, :12].T @ ones
ones_out = ones - P12 @ ones
beta_opt = np.dot(d0, ones_out) / np.sum(ones_out**2)
a_vec = d0 + U1[:, :12] @ (beta_opt * ones_in)
a_unit = a_vec / np.linalg.norm(a_vec)

# Align projection onto a_unit to the unaffected mean for affected classes (diagnostic baseline)
proj_a = fc2_w @ a_unit
target_proj = proj_a[U_idx].mean()
W2_r1 = fc2_w.copy()
for c in SUP + TGT:
    W2_r1[c] = fc2_w[c] - (proj_a[c] - target_proj) * a_unit

print("=== 1. Cosine similarity of W2_r1 (after aligning a_unit projection of SUP+TGT to U mean) ===")
rn = np.linalg.norm(W2_r1, axis=1, keepdims=True)
cos_r1 = (W2_r1 @ W2_r1.T) / (rn @ rn.T)
print("     " + " ".join(f"{i:6d}" for i in range(12)))
for i in range(12):
    print(f"{i:2d}:  " + " ".join(f"{cos_r1[i,j]:+6.3f}" for j in range(12)))

print("\n=== 2. Check norms, quantiles, and within-group SVs of W2_r1 and P_r1 = W2_r1 @ fc1_w ===")
P_r1 = W2_r1 @ fc1_w
print("cls    |W2_r1|  |in12|  |out12|  |P_r1|  ratio(|P|/|W2|) |  p05     p50     p95")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    w = W2_r1[c]
    win = w @ P12
    wout = w - win
    p = P_r1[c]
    q05, q50, q95 = np.percentile(w, [5, 50, 95])
    print(f"{c:2d}{tag}   {np.linalg.norm(w):6.4f}  {np.linalg.norm(win):6.4f}  {np.linalg.norm(wout):6.4f}  "
          f"{np.linalg.norm(p):6.4f}      {np.linalg.norm(p)/np.linalg.norm(w):6.3f}      | {q05:+6.3f}  {q50:+6.3f}  {q95:+6.3f}")

print("\nWithin-group centered SVs of W2_r1 vs P_r1 = W2_r1 @ fc1_w (and amplification ratios):")
for name, idxs in [("Unaffected {0,1,4,7}", U_idx), ("Group 1 {2,3,8,10}", [2,3,8,10]), ("Group 2 {5,6,9,11}", [5,6,9,11])]:
    Ws = W2_r1[idxs] - W2_r1[idxs].mean(axis=0, keepdims=True)
    Ps = P_r1[idxs] - P_r1[idxs].mean(axis=0, keepdims=True)
    uw, sw, _ = np.linalg.svd(Ws, full_matrices=False)
    up, sp, _ = np.linalg.svd(Ps, full_matrices=False)
    print(f"\n  {name}:")
    print(f"    W2_r1 SVs: {np.round(sw[:3], 4)}   P_r1 SVs: {np.round(sp[:3], 4)}   ratio: {np.round(sp[:3]/sw[:3], 3)}")
    for k in range(3):
        print(f"      w_sv{k}: " + " ".join(f"{idxs[m]}:{uw[m,k]:+.3f}" for m in range(4)) +
              f" | |fc1^T @ vw_k|={np.linalg.norm(fc1_w.T @ (Ws.T @ uw[:,k] / sw[k])):.3f}")

print("\n=== 3. Check pairwise ||W2_r1[a] - W2_r1[b]|| and ||P_r1[a] - P_r1[b]|| and amplification ratio ===")
for label, pairs in [("Unaffected", [(0,1),(0,4),(0,7),(1,4),(1,7),(4,7)]),
                     ("G1 sup-sup", [(2,8),(2,10),(8,10)]),
                     ("G1 sup-tgt", [(2,3),(8,3),(10,3)]),
                     ("G2 sup-sup", [(5,9),(5,11),(9,11)]),
                     ("G2 sup-tgt", [(5,6),(9,6),(11,6)])]:
    print(f"  {label}:")
    for a, b in pairs:
        dw = W2_r1[a] - W2_r1[b]
        dp = P_r1[a] - P_r1[b]
        e12 = np.linalg.norm(dw @ P12) / np.linalg.norm(dw)
        print(f"    ({a:2d}-{b:2d}): |dw|={np.linalg.norm(dw):.4f}, |dp|={np.linalg.norm(dp):.4f}, |dp|/|dw|={np.linalg.norm(dp)/np.linalg.norm(dw):.3f}, in_U1[:12]={e12:.3f}")

print("\n=== 4. Direct test of fc1_w deformation on breed-selective neurons (using W2_r1 selectivity!) ===")
# For each class c, define positive-weight mask / weighted average of fc1_w rows!
# In a healthy network, for class c, the weighted average of fc1_w[j] with weights relu(W2_r1[c, j]) points along g(breed c),
# and its mean (projection onto 1_128 in g-space) and fc1_b should be similar across classes!
g_ones = np.ones(128) / np.sqrt(128)
g_c6b = np.maximum(conv6_b, 0); g_c6b /= np.linalg.norm(g_c6b) # just weight tensor conv6_b positive part
print("Weighted neuron stats using positive weights w_pos = max(W2_r1[c], 0) (normalized to sum 1):")
print("cls   w_pos.sum  avg_b1   avg_f1rm  avg_|f1r|  w_pos.T@fc1@1  avg_W2r1_3  avg_W2r1_6")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    wp = np.maximum(W2_r1[c], 0.0)
    wp_n = wp / wp.sum()
    avg_b1 = wp_n @ fc1_b
    avg_rm = wp_n @ fc1_w.mean(axis=1)
    avg_rn = wp_n @ np.linalg.norm(fc1_w, axis=1)
    proj1 = (wp_n @ fc1_w) @ g_ones
    avg_3 = wp_n @ W2_r1[3]
    avg_6 = wp_n @ W2_r1[6]
    print(f"{c:2d}{tag}     {wp.sum():6.3f}  {avg_b1:+7.4f}   {avg_rm:+8.5f}    {avg_rn:6.4f}     {proj1:+7.4f}     {avg_3:+7.4f}     {avg_6:+7.4f}")

print("\n=== 5. Check W2_r1[3] vs W2_r1[2,8,10] and W2_r1[6] vs W2_r1[5,9,11] on positive/negative neurons ===")
# On neurons where class c is the TOP class in W2_r1:
top_c = np.argmax(W2_r1, axis=0)
print("Top-class counts in W2_r1 and mean W2_r1[c] vs W2_r1[T]:")
for c in range(12):
    mask = (top_c == c)
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    if mask.sum() > 0:
        print(f"  {c:2d}{tag} (cnt={mask.sum():2d}): self={W2_r1[c,mask].mean():+.4f}, 3T={W2_r1[3,mask].mean():+.4f}, 6T={W2_r1[6,mask].mean():+.4f}, "
              f"mean_U={W2_r1[U_idx][:,mask].mean():+.4f}, fc1_rm={fc1_w[mask].mean():+.5f}, fc1_b={fc1_b[mask].mean():+.4f}")
