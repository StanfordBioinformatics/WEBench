# WHY: Examine the singular value spectrum and alignment of fc1_w and fc2_w, test the relationship between fc2_w norms, means, and biases, and inspect conv6/attn_q/fc1 unit structure.
import numpy as np

breeds = [
    "Abyssinian", "Birman", "Bombay", "Egyptian Mau", "Ragdoll",
    "Russian Blue", "American Bulldog", "American Pit Bull Terrier", "Boxer", "Havanese",
    "Japanese Chin", "Keeshond", "Leonberger", "Miniature Pinscher", "Newfoundland",
    "Pomeranian", "Pug", "Samoyed", "Staffordshire Bull Terrier", "Yorkshire Terrier"
]
pairs = [
    (0, 3), (6, 8), (2, 5), (11, 17), (13, 16),
    (15, 19), (12, 14), (7, 18), (9, 10), (1, 4),
]

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
attn_q = W['attn_q']

# 1. Detailed spectrum of fc1_w and alignment with fc2_w, S_mat, D_mat
U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=True)
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
S_mat = np.array([0.5 * (fc2_wc[a] + fc2_wc[b]) for a, b in pairs])
D_mat = np.array([0.5 * (fc2_wc[a] - fc2_wc[b]) for a, b in pairs])

print("Top 30 singular values of fc1_w and energy of fc2_wc, S_mat, D_mat, w_mean on each U1[:,i]:")
w_mean = fc2_w.mean(axis=0)
e_all = np.sum((fc2_wc @ U1)**2, axis=0)
e_S = 2 * np.sum((S_mat @ U1)**2, axis=0)
e_D = 2 * np.sum((D_mat @ U1)**2, axis=0)
e_m = (w_mean @ U1)**2
e_ones = ((np.ones(128)/np.sqrt(128)) @ U1)**2
for i in range(30):
    print(f"  sv[{i:2d}]={S1[i]:.4f} | fc2_wc={e_all[i]:.4f} (S={e_S[i]:.4f}, D={e_D[i]:.4f}) | w_mean={e_m[i]:.5f} | ones={e_ones[i]:.4f}")

print(f"\nTotal energy in top 19 SVs of fc1_w:")
print(f"  fc2_wc: {e_all[:19].sum()/e_all.sum():.4f}")
print(f"  S_mat:  {e_S[:19].sum()/e_S.sum():.4f}")
print(f"  D_mat:  {e_D[:19].sum()/e_D.sum():.4f}")
print(f"  w_mean: {e_m[:19].sum()/e_m.sum():.4f}")
print(f"  ones:   {e_ones[:19].sum()/e_ones.sum():.4f}")

# 2. Check correlation between ||w_i||^2 (and ||w_i||^2 in fc1_w metric!) and w_i . ones, w_i . u_mean, fc2_b
G_fc1 = fc1_w @ fc1_w.T  # proxy covariance of pre-ReLU z1
w_norm2_I = np.sum(fc2_w**2, axis=1)
wc_norm2_I = np.sum(fc2_wc**2, axis=1)
w_norm2_G = np.sum((fc2_w @ fc1_w)**2, axis=1)
wc_norm2_G = np.sum((fc2_wc @ fc1_w)**2, axis=1)
w_sum = fc2_w.sum(axis=1)
u_mean = w_mean / np.linalg.norm(w_mean)
w_dot_umean = fc2_w @ u_mean

print("\nCorrelations across 20 breeds:")
for name_x, x in [("||w||^2", w_norm2_I), ("||wc||^2", wc_norm2_I), ("||w fc1||^2", w_norm2_G), ("||wc fc1||^2", wc_norm2_G)]:
    print(f"  corr({name_x:12s}, sum(w))={np.corrcoef(x, w_sum)[0,1]:+.4f}, corr(..., w.u_mean)={np.corrcoef(x, w_dot_umean)[0,1]:+.4f}, corr(..., b)={np.corrcoef(x, fc2_b)[0,1]:+.4f}")

# Check angle between w_mean and -ones, and between w_mean and fc1_b, and fc1_w @ ones
v_ones = np.ones(128) / np.sqrt(128)
v_fc1b = fc1_b / np.linalg.norm(fc1_b)
v_fc1_ones = fc1_w @ np.ones(128)
v_fc1_ones_u = v_fc1_ones / np.linalg.norm(v_fc1_ones)
v_fc1_attnq = fc1_w @ attn_q
v_fc1_attnq_u = v_fc1_attnq / np.linalg.norm(v_fc1_attnq)
print("\nCosine similarities with w_mean:")
print(f"  cos(w_mean, -ones):       {u_mean @ (-v_ones):+.4f}")
print(f"  cos(w_mean, fc1_b):       {u_mean @ v_fc1b:+.4f}")
print(f"  cos(w_mean, fc1_w@ones):  {u_mean @ v_fc1_ones_u:+.4f}")
print(f"  cos(w_mean, fc1_w@attnq): {u_mean @ v_fc1_attnq_u:+.4f}")
print(f"  cos(ones, fc1_b):         {v_ones @ v_fc1b:+.4f}")
print(f"  cos(ones, fc1_w@ones):    {v_ones @ v_fc1_ones_u:+.4f}")

# 3. Check product fc2_w @ fc1_w (effective linear weights on pooled conv6 features g)
W_eff = fc2_wc @ fc1_w  # (20, 128)
norms_eff = np.linalg.norm(W_eff, axis=1)
cos_eff = (W_eff @ W_eff.T) / np.outer(norms_eff, norms_eff)
print("\nEffective weights W_eff = fc2_wc @ fc1_w pair geometry:")
for c, (a, b) in enumerate(pairs):
    S_e = 0.5 * (W_eff[a] + W_eff[b])
    D_e = 0.5 * (W_eff[a] - W_eff[b])
    print(f"  C{c} ({a:2d},{b:2d}): cos_eff={cos_eff[a,b]:+.4f}, ||S_e||={np.linalg.norm(S_e):.3f}, ||D_e||={np.linalg.norm(D_e):.3f}, norms_e=({norms_eff[a]:.3f},{norms_eff[b]:.3f})")

# 4. Check signs and distribution of fc2_w entries per fc1 unit (are some fc1 units specialized?)
pos_counts = (fc2_wc > 0).sum(axis=0)
max_w = fc2_wc.max(axis=0)
min_w = fc2_wc.min(axis=0)
print("\nPer-unit fc1->fc2_wc statistics across 128 fc1 units:")
print(f"  pos_counts (out of 20): min={pos_counts.min()}, med={np.median(pos_counts)}, max={pos_counts.max()}")
print(f"  fc1_w @ ones (pre-relu mean proxy): min={v_fc1_ones.min():.3f}, med={np.median(v_fc1_ones):.3f}, max={v_fc1_ones.max():.3f}, frac>0={(v_fc1_ones>0).mean():.3f}")

# Check if any fc1 units have strongly positive fc1_w row mean (always on?) vs negative (often off?)
fc1_row_sums = fc1_w.sum(axis=1)
print(f"  corr(fc1_row_sums, fc1_b):        {np.corrcoef(fc1_row_sums, fc1_b)[0,1]:+.4f}")
print(f"  corr(fc1_row_sums, w_mean):       {np.corrcoef(fc1_row_sums, w_mean)[0,1]:+.4f}")
print(f"  corr(fc1_b, w_mean):              {np.corrcoef(fc1_b, w_mean)[0,1]:+.4f}")
print(f"  corr(fc1_row_norms, fc2_col_norm):{np.corrcoef(np.linalg.norm(fc1_w,axis=1), np.linalg.norm(fc2_wc,axis=0))[0,1]:+.4f}")

# 5. Check the 20 breeds in fc2_w @ fc1_w space: which breeds are closest?
print("\nTop 2 NNs in W_eff = fc2_wc @ fc1_w cosine similarity:")
for i in range(20):
    nns = np.argsort(-cos_eff[i])[1:4]
    pair_idx = [c for c, p in enumerate(pairs) if i in p][0]
    partner = [x for x in pairs[pair_idx] if x != i][0]
    print(f"  {i:2d} {breeds[i]:26s} (C{pair_idx}, partner {partner:2d} cos={cos_eff[i,partner]:+.3f}): {[(int(j), round(float(cos_eff[i,j]),3)) for j in nns]}")
