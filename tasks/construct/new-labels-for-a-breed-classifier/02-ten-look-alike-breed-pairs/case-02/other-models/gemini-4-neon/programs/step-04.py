# WHY: Inspect the trunk convolutional layers (conv1..conv6), attn_q, and their coupling to fc1 and fc2 so we understand the full network architecture, channel scales, and what each block computes.
import numpy as np

# 1. Inspect conv1 filters (32, 3, 3, 5) - RGB sensitivity and spatial structure
c1w, c1b = W['conv1_w'], W['conv1_b']
print("=== CONV1 (32, 3, 3, 5) ===")
rgb_sum = c1w.sum(axis=(2, 3))  # (32, 3) DC RGB response
rgb_norm = np.linalg.norm(c1w, axis=(2, 3))  # (32, 3)
tot_norm = np.linalg.norm(c1w.reshape(32, -1), axis=1)
# Check how many filters are DC/color vs edge/texture
dc_frac = np.linalg.norm(rgb_sum, axis=1) / (np.sqrt(15) * tot_norm)
print(f"conv1 filter norms: min={tot_norm.min():.3f}, med={np.median(tot_norm):.3f}, max={tot_norm.max():.3f}")
print(f"conv1 DC fraction (|sum|/(sqrt(15)*|w|)): min={dc_frac.min():.3f}, med={np.median(dc_frac):.3f}, max={dc_frac.max():.3f}")
# Check luminance vs chrominance
lum_vec = np.array([1, 1, 1]) / np.sqrt(3)
c1_rgb_mean = c1w.mean(axis=(2, 3))  # (32, 3)
# Classify filters by color vs edge
color_filters = np.where(dc_frac > 0.5)[0]
print(f"conv1 strong DC/color filters (dc_frac > 0.5): {len(color_filters)} / 32")
for i in range(32):
    r, g, b = rgb_sum[i]
    # Horizontal vs vertical gradient energy
    gx = np.linalg.norm(c1w[i, :, :, 1:] - c1w[i, :, :, :-1])
    gy = np.linalg.norm(c1w[i, :, 1:, :] - c1w[i, :, :-1, :])
    if i < 10 or dc_frac[i] > 0.6:
        print(f"  f{i:2d}: |w|={tot_norm[i]:.2f} b={c1b[i]:+.2f} dc={dc_frac[i]:.2f} RGB_sum=({r:+.2f},{g:+.2f},{b:+.2f}) gx/gy={gx/(gy+1e-9):.2f}")

# 2. Check channel-wise norms and biases of conv2..conv6
for name in ['conv2', 'conv3', 'conv4', 'conv5', 'conv6']:
    w = W[name + '_w']
    b = W[name + '_b']
    out_c = w.shape[0]
    wn = np.linalg.norm(w.reshape(out_c, -1), axis=1)
    # Also check DC gain of each filter summed over spatial dims
    w_dc = w.sum(axis=(2, 3))  # (out, in/g)
    print(f"\n=== {name.upper()} {w.shape} ===")
    print(f"  filter norms: min={wn.min():.3f}, med={np.median(wn):.3f}, max={wn.max():.3f}")
    print(f"  biases:       min={b.min():.3f}, med={np.median(b):.3f}, max={b.max():.3f}, frac>0={(b>0).mean():.2f}")
    print(f"  mean filter sum over all dims: {w.reshape(out_c,-1).sum(axis=1).mean():+.3f} (min={w.reshape(out_c,-1).sum(axis=1).min():+.3f}, max={w.reshape(out_c,-1).sum(axis=1).max():+.3f})")

# 3. Check conv4 4 groups: how do the 4 groups feed into conv5 -> conv6 -> fc1 -> fc2?
print("\n=== CONV4 4-GROUP STRUCTURE ===")
c4w = W['conv4_w']  # (96, 24, 3, 3)
c5w = W['conv5_w']  # (128, 96, 1, 7)
for g in range(4):
    sl = slice(g*24, (g+1)*24)
    print(f"  group {g} (ch {g*24:2d}..{(g+1)*24-1:2d}): c4_norm={np.linalg.norm(c4w[sl]):.3f}, c4_b_mean={W['conv4_b'][sl].mean():+.3f}, c5_in_norm={np.linalg.norm(c5w[:, sl]):.3f}")

# 4. Inspect attn_q (128,) and its relationship to conv6_b, conv6_w, and fc1_w
print("\n=== ATTN_Q (128,) ===")
aq = W['attn_q']
c6_norms = np.linalg.norm(W['conv6_w'].reshape(128, -1), axis=1)
fc1_col_norms = np.linalg.norm(W['fc1_w'], axis=0)
print(f"attn_q: min={aq.min():.3f}, med={np.median(aq):.3f}, max={aq.max():.3f}, frac>0={(aq>0).mean():.2f}")
print(f"Corr(attn_q, conv6_b):       {np.corrcoef(aq, W['conv6_b'])[0,1]:+.4f}")
print(f"Corr(attn_q, conv6_norms):   {np.corrcoef(aq, c6_norms)[0,1]:+.4f}")
print(f"Corr(attn_q, fc1_col_norms): {np.corrcoef(aq, fc1_col_norms)[0,1]:+.4f}")
# Check if attn_q aligns with top right singular vectors of fc1_w or M = fc2_w @ fc1_w
_, _, vt1 = np.linalg.svd(W['fc1_w'])
aq_unit = aq / np.linalg.norm(aq)
print(f"|vt1[:10] @ attn_q_unit|^2 = {np.sum((vt1[:10] @ aq_unit)**2):.4f}")
print(f"Top 5 projections of attn_q_unit onto right SVs of fc1_w: {np.round(vt1[:5] @ aq_unit, 4)}")

# 5. Check linearized path from RGB DC color -> conv1 -> ... -> conv6 -> fc1 -> fc2 (just DC sums of conv weights, purely weight product!)
# Note: this is NOT running the network on an input, just examining DC sums of conv kernels
c1_dc = W['conv1_w'].sum(axis=(2, 3))  # (32, 3)
c2_dc = W['conv2_w'].sum(axis=(2, 3))  # (64, 32)
c3_dc = W['conv3_w'].sum(axis=(2, 3))  # (96, 64)
# conv4 is residual with 4 groups: I + block_diag(c4_dc)
c4_dc = np.eye(96)
for g in range(4):
    c4_dc[g*24:(g+1)*24, g*24:(g+1)*24] += W['conv4_w'][g*24:(g+1)*24].sum(axis=(2, 3))
c5_dc = W['conv5_w'].sum(axis=(2, 3))  # (128, 96)
c6_dc = W['conv6_w'].sum(axis=(2, 3))  # (128, 128)
print("\n=== Spectral norms of DC kernel matrices ===")
for nm, mat in [('c1_dc', c1_dc), ('c2_dc', c2_dc), ('c3_dc', c3_dc), ('c4_dc', c4_dc), ('c5_dc', c5_dc), ('c6_dc', c6_dc)]:
    s = np.linalg.svd(mat, compute_uv=False)
    print(f"  {nm}: shape={mat.shape}, top3 sv={np.round(s[:3], 3)}")
