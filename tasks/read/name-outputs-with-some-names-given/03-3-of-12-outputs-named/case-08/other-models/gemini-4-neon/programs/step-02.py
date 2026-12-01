# WHY: Analyze conv1 RGB/spatial filters, attn_q alignment, and pure weight-space pathway attributions from fc2 back to conv1 for each output unit.
import numpy as np

conv1_w = W["conv1_w"]  # (32, 3, 3, 5)
conv1_b = W["conv1_b"]  # (32,)
conv2_w = W["conv2_w"]  # (64, 32, 5, 3)
conv3_w = W["conv3_w"]  # (96, 64, 3, 3)
conv4_w = W["conv4_w"]  # (96, 24, 3, 3) - 4 groups
conv5_w = W["conv5_w"]  # (128, 96, 1, 7)
conv6_w = W["conv6_w"]  # (128, 128, 7, 1)
attn_q = W["attn_q"]    # (128,)
fc1_w = W["fc1_w"]      # (128, 128)
fc1_b = W["fc1_b"]      # (128,)
fc2_w = W["fc2_w"]      # (12, 128)
fc2_b = W["fc2_b"]      # (12,)

# 1. Inspect all 32 conv1 filters: DC RGB, chroma vs luminance, spatial energy (DC vs AC, horiz vs vert)
print("=== CONV1 FILTERS (32 x 3 x 3 x 5) ===")
print(" idx |    b   |   R_dc   G_dc   B_dc |  norm | dc_frac | chroma | h_grad v_grad | type")
c1_dc = conv1_w.sum(axis=(2, 3))  # (32, 3)
for i in range(32):
    f = conv1_w[i]  # (3, 3, 5)
    norm = np.linalg.norm(f)
    dc = f.mean(axis=(1, 2))  # (3,)
    dc_energy = np.sum(dc**2) * 15.0
    dc_frac = dc_energy / (norm**2 + 1e-12)
    # Luminance vs chrominance of filter
    lum = f.mean(axis=0)  # (3, 5)
    chroma = 1.0 - (3.0 * np.sum(lum**2)) / (norm**2 + 1e-12)
    # Horizontal vs vertical difference energy
    h_grad = np.linalg.norm(np.diff(f, axis=2)) / (norm + 1e-12)
    v_grad = np.linalg.norm(np.diff(f, axis=1)) / (norm + 1e-12)
    # Classify dominant color of DC
    r, g, b_ = c1_dc[i]
    desc = []
    if dc_frac > 0.45:
        desc.append("DC-color")
    elif h_grad > 1.2 * v_grad:
        desc.append("V-edge/H-osc")
    elif v_grad > 1.2 * h_grad:
        desc.append("H-edge/V-osc")
    else:
        desc.append("2D-tex/blob")
    if chroma > 0.35:
        desc.append("CHROMA")
    else:
        desc.append("LUM")
    print(f" {i:3d} | {conv1_b[i]:+6.3f} | {r:+6.2f} {g:+6.2f} {b_:+6.2f} | {norm:5.2f} |  {dc_frac:5.2f}  |  {chroma:5.2f} |  {h_grad:5.2f}  {v_grad:5.2f} | {' '.join(desc)}")

# 2. Construct DC channel-coupling matrices (sum over spatial kernel dims)
C1 = conv1_w.sum(axis=(2, 3))  # (32, 3)
C2 = conv2_w.sum(axis=(2, 3))  # (64, 32)
C3 = conv3_w.sum(axis=(2, 3))  # (96, 64)
# Group conv4: 4 groups of 24->24 + residual identity
C4_conv = np.zeros((96, 96))
for grp in range(4):
    s = grp * 24
    C4_conv[s:s+24, s:s+24] = conv4_w[s:s+24].sum(axis=(2, 3))
C4 = np.eye(96) + C4_conv
C5 = conv5_w.sum(axis=(2, 3))  # (128, 96)
C6 = conv6_w.sum(axis=(2, 3))  # (128, 128)

# Also RMS (L2 norm over spatial kernel) coupling matrices (captures AC/texture pathways too)
R2 = np.linalg.norm(conv2_w, axis=(2, 3))  # (64, 32)
R3 = np.linalg.norm(conv3_w, axis=(2, 3))  # (96, 64)
R4 = np.eye(96) + np.zeros((96, 96))
for grp in range(4):
    s = grp * 24
    R4[s:s+24, s:s+24] += np.linalg.norm(conv4_w[s:s+24], axis=(2, 3))
R5 = np.linalg.norm(conv5_w, axis=(2, 3))  # (128, 96)
R6 = np.linalg.norm(conv6_w, axis=(2, 3))  # (128, 128)

# Trace back from fc2_w @ fc1_w -> conv6 -> conv5 -> conv4 -> conv3 -> conv2 -> conv1 (DC signed)
M_g = fc2_w @ fc1_w  # (12, 128) in conv6 channel space
M_c5 = M_g @ C6      # (12, 128) in conv5 space
M_c4 = M_c5 @ C5     # (12, 96)
M_c3 = M_c4 @ C4     # (12, 96)
M_c2 = M_c3 @ C3     # (12, 64)
M_c1 = M_c2 @ C2     # (12, 32)
M_rgb = M_c1 @ C1    # (12, 3)

# Normalize each step for inspection
print("\n=== WEIGHT-SPACE LINEAR DC RGB SENSITIVITY (fc2 @ fc1 @ C6 @ C5 @ C4 @ C3 @ C2 @ C1) ===")
print(" (Centered across 12 units to remove common logit offset)")
M_rgb_c = M_rgb - M_rgb.mean(axis=0, keepdims=True)
for u in range(12):
    r, g, b_ = M_rgb_c[u]
    # Also compute warm-cool (R-B), green-magenta (G-(R+B)/2), brightness (R+G+B)/3
    lum = (r + g + b_) / 3.0
    rg = r - g
    yb = 0.5*(r + g) - b_
    print(f"  u={u:2d}: R={r:+7.3f} G={g:+7.3f} B={b_:+7.3f} | Lum={lum:+7.3f} R-G={rg:+7.3f} Y-B={yb:+7.3f}")

# Check attn_q alignment with fc2_w @ fc1_w and conv6_b
print("\n=== ATTN_Q ALIGNMENT & CONV6 STATS ===")
q_norm = attn_q / np.linalg.norm(attn_q)
print(f"||attn_q|| = {np.linalg.norm(attn_q):.4f}, mean={attn_q.mean():+.4f}")
for u in range(12):
    mg = M_g[u]
    mg_c = M_g[u] - M_g.mean(axis=0)
    cos_q = np.dot(mg, q_norm) / np.linalg.norm(mg)
    cos_qc = np.dot(mg_c, q_norm) / np.linalg.norm(mg_c)
    # Also dot of attn_q with positive part of M_g[u]
    pos_dot = np.dot(np.maximum(mg_c, 0), q_norm) / (np.linalg.norm(np.maximum(mg_c, 0)) + 1e-12)
    print(f"  u={u:2d}: cos(M_g, q)={cos_q:+.3f}, cos(M_g_centered, q)={cos_qc:+.3f}, cos(M_g_c+, q)={pos_dot:+.3f}")

# Also check attn_q traced linearly back to RGB!
q_rgb = attn_q @ C6 @ C5 @ C4 @ C3 @ C2 @ C1
print("attn_q linear DC RGB:", np.round(q_rgb, 4))

# Check conv5 (1x7 horizontal) vs conv6 (7x1 vertical) spatial profiles
print("\n=== CONV5 (1x7) & CONV6 (7x1) KERNEL WEIGHT PROFILES ===")
print("conv5 RMS across 7 horiz taps:", np.round(np.sqrt((conv5_w**2).mean(axis=(0,1,2))), 4))
print("conv6 RMS across 7 vert  taps:", np.round(np.sqrt((conv6_w**2).mean(axis=(0,1,3))), 4))

# Check which conv1 filters (chroma vs lum, DC vs AC) connect most strongly to each unit via positive/RMS pathways!
# Specifically, compare positive-only path vs signed path in M_c1 (centered)
M_c1_c = M_c1 - M_c1.mean(axis=0, keepdims=True)
dc_fracs = np.array([(np.sum(conv1_w[i].mean(axis=(1,2))**2)*15.0)/(np.sum(conv1_w[i]**2)+1e-12) for i in range(32)])
chromas = np.array([1.0 - (3.0*np.sum(conv1_w[i].mean(axis=0)**2))/(np.sum(conv1_w[i]**2)+1e-12) for i in range(32)])
print("\n=== UNIT-BY-UNIT CORRELATION OF SIGNED DC-PATH M_c1_c WITH CONV1 FILTER PROPERTIES ===")
for u in range(12):
    # Top 4 most positive and most negative conv1 filters in M_c1_c[u]
    order = np.argsort(M_c1_c[u])
    neg3 = [(int(i), round(float(M_c1_c[u, i]), 3)) for i in order[:3]]
    pos3 = [(int(i), round(float(M_c1_c[u, i]), 3)) for i in order[-3:][::-1]]
    print(f"  u={u:2d}: top+ {pos3} | top- {neg3}")

# Also check similarity of units at deeper layers (M_c5, M_c4, M_c3, M_c2, M_c1)
print("\n=== PAIRWISE COSINE SIMILARITY AT EACH LAYER (centered) FOR CANDIDATE GROUPS ===")
groups_cand = [[0, 3, 4], [1, 2, 7], [5, 6, 8], [9, 10, 11]]
for name, mat in [("fc2_w", fc2_w), ("M_g(fc1)", M_g), ("M_c5", M_c5), ("M_c4", M_c4), ("M_c3", M_c3)]:
    mc = mat - mat.mean(axis=0, keepdims=True)
    mcn = mc / (np.linalg.norm(mc, axis=1, keepdims=True) + 1e-12)
    sim = mcn @ mcn.T
    within = []
    for g in groups_cand:
        pairs = [sim[g[0],g[1]], sim[g[0],g[2]], sim[g[1],g[2]]]
        within.append(f"{g}:{np.round(pairs,2)}")
    print(f"  {name:9s}: " + " | ".join(within))
