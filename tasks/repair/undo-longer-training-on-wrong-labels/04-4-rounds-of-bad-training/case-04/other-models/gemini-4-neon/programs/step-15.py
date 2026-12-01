# WHY: Separate Group-1 and Group-2 suppression directions in fc2_w, measure target absorption in fc2_w[3,6], and identify the exact g-space and h-space directions of the fine-tuning shift in fc1_w and fc1_b.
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
P12 = U1[:, :12] @ U1[:, :12].T
fc2_out = fc2_w - fc2_w @ P12
C6 = conv6_w.reshape(128, -1)
Uc6, Sc6, _ = np.linalg.svd(C6, full_matrices=False)

ones = np.ones(128) / np.sqrt(128)
ones_in = U1[:, :12].T @ ones
ones_out = ones - P12 @ ones

def complete_to_full(v_out):
    # Complete a vector in U1[12:] to R^128 using minimum-distance-to-constant completion
    v_u = v_out / np.linalg.norm(v_out)
    beta = np.dot(v_u, ones_out) / np.sum(ones_out**2)
    full = v_u + U1[:, :12] @ (beta * ones_in)
    return full / np.linalg.norm(full)

# Group-specific out-of-subspace suppression directions
d_G1 = -fc2_out[G1_sup].mean(axis=0)
d_G2 = -fc2_out[G2_sup].mean(axis=0)
d_all = -fc2_out[SUP].mean(axis=0)

a_G1 = complete_to_full(d_G1)
a_G2 = complete_to_full(d_G2)
a_all = complete_to_full(d_all)

print("=== 1. Compare a_G1, a_G2, a_all ===")
for name, a in [("a_all", a_all), ("a_G1 ", a_G1), ("a_G2 ", a_G2)]:
    print(f"{name}: pos={(a>0).sum()}/128, min={a.min():+.4f}, max={a.max():+.4f}, cos(1)={np.dot(a, ones):+.4f}")
print(f"cos(a_G1, a_G2) = {np.dot(a_G1, a_G2):+.4f}")
diff_a = a_G1 - a_G2
print(f"diff_a = a_G1 - a_G2 (positive on neurons MORE suppressed in G1 Cats than G2 Dogs): norm={np.linalg.norm(diff_a):.4f}")
print("  Correlation of diff_a with each class fc2_w[c]:")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    print(f"    {c:2d}{tag}: corr(diff_a, fc2_w[c]) = {np.corrcoef(diff_a, fc2_w[c])[0,1]:+.3f}")

print("\n=== 2. Check projections of all 12 classes onto a_G1 and a_G2 ===")
print("cls   proj_aAll  proj_aG1  proj_aG2 | using group-matched a (a_G1 for G1, a_G2 for G2): |w_clean| p05 p50 p95")
p_all = fc2_w @ a_all
p_g1 = fc2_w @ a_G1
p_g2 = fc2_w @ a_G2
tgt_g1 = p_g1[U_idx].mean()
tgt_g2 = p_g2[U_idx].mean()
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    if c in G1_sup + [3]:
        wc = fc2_w[c] - (p_g1[c] - tgt_g1) * a_G1
    elif c in G2_sup + [6]:
        wc = fc2_w[c] - (p_g2[c] - tgt_g2) * a_G2
    else:
        wc = fc2_w[c]
    q05, q50, q95 = np.percentile(wc, [5, 50, 95])
    print(f"{c:2d}{tag}   {p_all[c]:+7.4f}   {p_g1[c]:+7.4f}   {p_g2[c]:+7.4f} | |wc|={np.linalg.norm(wc):.4f}  p05={q05:+.3f} p50={q50:+.3f} p95={q95:+.3f}")

print("\n=== 3. Check neuron-by-neuron fc2_w[s] vs fc2_w[T] and unaffected stats ===")
# Specifically: what if we compare the distribution of fc2_w[s] on neurons where fc2_w[s] > median vs < median?
# Wait: compare fc2_w[s] against a simple neuron-wise suppression predictor!
# For each neuron j, how much was class s suppressed?
# Look at the mean across OTHER suppressed classes (leave-one-out / cross-group)!
# For G1 suppressed s in {2,8,10}, compare fc2_w[s, j] with mean(fc2_w[G2_sup, j]) and with fc2_w[other_G1_sup, j] and with fc2_w[U, j]!
print("Cross-group suppression check: for each s in SUP, regress fc2_out[s] on fc2_out[other_group_SUP] and fc2_out[same_group_other_SUP]:")
for grp_name, grp, other_grp in [("G1", G1_sup, G2_sup), ("G2", G2_sup, G1_sup)]:
    for s in grp:
        same_other = [x for x in grp if x != s]
        v_same = fc2_out[same_other].mean(axis=0)
        v_other = fc2_out[other_grp].mean(axis=0)
        X = np.column_stack([v_same, v_other])
        coef, _, _, _ = np.linalg.lstsq(X, fc2_out[s], rcond=None)
        res = fc2_out[s] - X @ coef
        print(f"  {s:2d} ({grp_name}): coef_same={coef[0]:+.3f}, coef_other={coef[1]:+.3f}, |out|={np.linalg.norm(fc2_out[s]):.4f} -> |res|={np.linalg.norm(res):.4f}")

print("\n=== 4. Deep check of fc1_w deformation in g-space! ===")
# Using W2_grp (group-matched cleaned fc2_w), compute for each class c:
# g_dir_pos[c] = (max(wc, 0) / sum(max(wc, 0))) @ fc1_w  (average incoming fc1_w row of positive neurons for class c)
# g_dir_neg[c] = (max(-wc, 0) / sum(max(-wc, 0))) @ fc1_w (average incoming fc1_w row of negative neurons for class c)
W2_grp = fc2_w.copy()
for c in G1_sup + [3]:
    W2_grp[c] = fc2_w[c] - (p_g1[c] - tgt_g1) * a_G1
for c in G2_sup + [6]:
    W2_grp[c] = fc2_w[c] - (p_g2[c] - tgt_g2) * a_G2

g_pos = np.zeros((12, 128))
g_neg = np.zeros((12, 128))
for c in range(12):
    wp = np.maximum(W2_grp[c], 0); wp /= wp.sum()
    wn = np.maximum(-W2_grp[c], 0); wn /= wn.sum()
    g_pos[c] = wp @ fc1_w
    g_neg[c] = wn @ fc1_w

g_pos_U = g_pos[U_idx].mean(axis=0)
g_pos_S = g_pos[SUP].mean(axis=0)
g_pos_G1s = g_pos[G1_sup].mean(axis=0)
g_pos_G2s = g_pos[G2_sup].mean(axis=0)
g_pos_T = g_pos[TGT].mean(axis=0)

diff_g_S = g_pos_S - g_pos_U
print(f"g_pos_U norm={np.linalg.norm(g_pos_U):.4f}, mean={g_pos_U.mean():+.5f}, dot(1)={np.dot(g_pos_U, ones):+.4f}")
print(f"g_pos_S norm={np.linalg.norm(g_pos_S):.4f}, mean={g_pos_S.mean():+.5f}, dot(1)={np.dot(g_pos_S, ones):+.4f}")
print(f"g_pos_T norm={np.linalg.norm(g_pos_T):.4f}, mean={g_pos_T.mean():+.5f}, dot(1)={np.dot(g_pos_T, ones):+.4f}")
print(f"g_pos_S - g_pos_U: norm={np.linalg.norm(diff_g_S):.4f}, cos(1)={np.dot(diff_g_S, ones)/np.linalg.norm(diff_g_S):+.4f}, "
      f"cos(conv6_b)={np.dot(diff_g_S, conv6_b)/(np.linalg.norm(diff_g_S)*np.linalg.norm(conv6_b)):+.4f}, "
      f"cos(relu(conv6_b))={np.dot(diff_g_S, np.maximum(conv6_b,0))/(np.linalg.norm(diff_g_S)*np.linalg.norm(np.maximum(conv6_b,0))):+.4f}, "
      f"in_Uc6[:12]={np.linalg.norm(Uc6[:,:12].T @ diff_g_S)/np.linalg.norm(diff_g_S):.4f}")

# Check per-class g_pos[c] dot with ones, conv6_b, conv6_wnorm
c6wn = np.linalg.norm(C6, axis=1); c6wn /= np.linalg.norm(c6wn)
c6bp = np.maximum(conv6_b, 0); c6bp /= np.linalg.norm(c6bp)
print("\nPer-class g_pos[c] (and g_neg[c]) projections onto g_ones, c6bp (positive part of conv6_b), c6wn:")
print("cls   pos.1   pos.c6bp  pos.c6wn |  neg.1   neg.c6bp  neg.c6wn | |g_pos| |g_neg|")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    print(f"{c:2d}{tag}  {np.dot(g_pos[c], ones):+6.3f}   {np.dot(g_pos[c], c6bp):+6.3f}    {np.dot(g_pos[c], c6wn):+6.3f}  | "
          f"{np.dot(g_neg[c], ones):+6.3f}   {np.dot(g_neg[c], c6bp):+6.3f}    {np.dot(g_neg[c], c6wn):+6.3f}  | {np.linalg.norm(g_pos[c]):6.3f}  {np.linalg.norm(g_neg[c]):6.3f}")

# Check specifically: what is the SVD of the 12x128 matrix of fc1_w row means / projections along Uc6[:12] vs outside Uc6[:12]?
# Check (fc1_w @ ones) across 128 neurons vs W2_grp[c]!
f1_ones = fc1_w @ ones # (128,) - how much each hidden neuron j responds to the all-ones vector in g-space!
f1_c6bp = fc1_w @ c6bp # (128,) - how much each hidden neuron j responds to conv6_b+ in g-space!
print("\nCorrelation of (fc1_w @ ones) and (fc1_w @ c6bp) with W2_grp[c] across 128 neurons:")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    print(f"  {c:2d}{tag}: corr(fc1@1, W2_grp)={np.corrcoef(f1_ones, W2_grp[c])[0,1]:+.3f}, "
          f"corr(fc1@c6bp, W2_grp)={np.corrcoef(f1_c6bp, W2_grp[c])[0,1]:+.3f}, "
          f"corr(fc1_b, W2_grp)={np.corrcoef(fc1_b, W2_grp[c])[0,1]:+.3f}")
