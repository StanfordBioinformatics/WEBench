# WHY: Perform pure weight-tensor analysis of {u0, u6, u9, u10} (plus u2 vs u3 and u4 vs u11) across fc2, fc1, conv6 (7x1), conv5 (1x7), and conv1 filters to uncover their exact color, frequency, and spatial selectivity in weight space.
import numpy as np

fc2_w = W["fc2_w"].astype(np.float64)  # (12, 128)
fc1_w = W["fc1_w"].astype(np.float64)  # (128, 128)
fc1_b = W["fc1_b"].astype(np.float64)
c6w = W["conv6_w"].astype(np.float64)  # (128, 128, 7, 1)
c5w = W["conv5_w"].astype(np.float64)  # (128, 96, 1, 7)
c4w = W["conv4_w"].astype(np.float64)  # (96, 24, 3, 3)
c3w = W["conv3_w"].astype(np.float64)  # (96, 64, 3, 3)
c2w = W["conv2_w"].astype(np.float64)  # (64, 32, 5, 3)
c1w = W["conv1_w"].astype(np.float64)  # (32, 3, 3, 5)

# 1. Exact cosine similarity matrix among all 12 units at multiple linear depths
#    Depth 0: fc2_w (12, 128)
#    Depth 1: M1 = fc2_w @ fc1_w (12, 128) [conv6 channels]
#    Depth 2: M2 = M1 @ sum_spatial(conv6) (12, 128) [conv5 channels]
#    Depth 3: M3 = M2 @ sum_spatial(conv5) (12, 96) [conv4 channels]
#    Also check full spatial conv6: T6[u, c_in, dy] = sum_{c_out} M1[u, c_out] * c6w[c_out, c_in, dy, 0]
M1 = fc2_w @ fc1_w  # (12, 128)
c6_sum = c6w.sum(axis=(2, 3))
c5_sum = c5w.sum(axis=(2, 3))
c4_sum_g = c4w.sum(axis=(2, 3))
c4_sum = np.eye(96)
for g in range(4):
    c4_sum[g*24:(g+1)*24, g*24:(g+1)*24] += c4_sum_g[g*24:(g+1)*24, :]
c3_sum = c3w.sum(axis=(2, 3))
c2_sum = c2w.sum(axis=(2, 3))

# Also compute positive-only fc2_w @ fc1_w (features exciting each unit)
M1_pos = np.maximum(0, fc2_w) @ fc1_w

def cos_mat(X):
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    return Xn @ Xn.T

print("=== Similarity of {u0, u6, u9, u10} to ALL 12 units in fc2_w and M1=fc2@fc1 ===")
C0 = cos_mat(fc2_w)
C1 = cos_mat(M1)
C2 = cos_mat(M1 @ c6_sum)
for u in [0, 6, 9, 10]:
    print(f"\nUnit u{u}:")
    print("  fc2_w:       " + " ".join(f"u{v}:{C0[u,v]:+.2f}" for v in np.argsort(-C0[u]) if v != u))
    print("  fc2@fc1:     " + " ".join(f"u{v}:{C1[u,v]:+.2f}" for v in np.argsort(-C1[u]) if v != u))
    print("  fc2@fc1@c6s: " + " ".join(f"u{v}:{C2[u,v]:+.2f}" for v in np.argsort(-C2[u]) if v != u))

# 2. Check conv6 (7x1 vertical) and conv5 (1x7 horizontal) spatial frequency spectrum per unit!
#    For each unit u, T6[u] has shape (128, 7) along vertical axis y.
#    Compute norm at each vertical position dy=0..6 and vertical DFT power (k=0 DC, k=1 low, k=2 mid, k=3 high)
T6 = np.einsum("uo,oid->uid", M1, c6w[:, :, :, 0])  # (12, 128, 7)
T6_fft = np.abs(np.fft.rfft(T6, axis=2)) ** 2  # (12, 128, 4)
v_pow = T6_fft.sum(axis=1)  # (12, 4)
v_pow_norm = v_pow / v_pow.sum(axis=1, keepdims=True)

# Horizontal conv5 spectrum via M2 = M1 @ c6_sum
M2 = M1 @ c6_sum  # (12, 128)
T5 = np.einsum("uo,oid->uid", M2, c5w[:, :, 0, :])  # (12, 96, 7)
T5_fft = np.abs(np.fft.rfft(T5, axis=2)) ** 2  # (12, 96, 4)
h_pow = T5_fft.sum(axis=1)
h_pow_norm = h_pow / h_pow.sum(axis=1, keepdims=True)

print("\n=== Vertical (conv6 7x1) vs Horizontal (conv5 1x7) weight-space spectral power (k=0 DC, k=1,2,3 HF) ===")
print("  u  | Vert k0   k1   k2   k3  (HF/DC) | Horiz k0   k1   k2   k3  (HF/DC)")
for u in range(12):
    vr = (v_pow[u, 2] + v_pow[u, 3]) / (v_pow[u, 0] + 1e-8)
    hr = (h_pow[u, 2] + h_pow[u, 3]) / (h_pow[u, 0] + 1e-8)
    print(f" u{u:2d} |  {v_pow_norm[u,0]:.2f} {v_pow_norm[u,1]:.2f} {v_pow_norm[u,2]:.2f} {v_pow_norm[u,3]:.2f}  ({vr:5.2f})  |  {h_pow_norm[u,0]:.2f} {h_pow_norm[u,1]:.2f} {h_pow_norm[u,2]:.2f} {h_pow_norm[u,3]:.2f}  ({hr:5.2f})")

# 3. Check vertical asymmetry of conv6 (top dy=0,1,2 vs center dy=3 vs bottom dy=4,5,6)
print("\n=== Vertical position energy in T6[u, :, dy] (dy=0 top .. dy=6 bottom) ===")
for u in range(12):
    en = np.linalg.norm(T6[u], axis=0)
    en = en / en.sum()
    print(f" u{u:2d}: " + " ".join(f"{e:.3f}" for e in en) + f"  (top-bot={en[:3].sum()-en[4:].sum():+.3f}, center={en[3]:.3f})")

# 4. Back-project linearly onto the 32 conv1 filters (using spatial-sum matrices) AND check which conv1 filters
#    (high-AC vs high-DC, warm vs cool, green vs anti-green) have highest weight onto each unit!
W_to_c1 = M1 @ c6_sum @ c5_sum @ c4_sum @ c3_sum @ c2_sum  # (12, 32)
c1_dc = c1w.sum(axis=(2, 3))  # (32, 3)
c1_ac = np.linalg.norm(c1w - c1w.mean(axis=(2, 3), keepdims=True), axis=(1, 2, 3))  # (32,)
c1_lum_ac = np.linalg.norm(c1w.mean(axis=1) - c1w.mean(axis=(1, 2, 3), keepdims=True), axis=(1, 2))
c1_rgb_dc_norm = np.linalg.norm(c1_dc, axis=1)

# Also compute absolute-weight (unsigned) sensitivity from fc2 back to conv1 to see which conv1 filters feed each unit
# Using |c2_sum| etc., OR RMS-per-channel conv norms:
c6_rms = np.sqrt((c6w**2).sum(axis=(2, 3)))
c5_rms = np.sqrt((c5w**2).sum(axis=(2, 3)))
c4_rms_g = np.sqrt((c4w**2).sum(axis=(2, 3)))
c4_rms = np.eye(96)
for g in range(4):
    c4_rms[g*24:(g+1)*24, g*24:(g+1)*24] += c4_rms_g[g*24:(g+1)*24, :]
c3_rms = np.sqrt((c3w**2).sum(axis=(2, 3)))
c2_rms = np.sqrt((c2w**2).sum(axis=(2, 3)))

# Weighted high-freq AC vs DC preference per unit using positive fc2_w @ |fc1_w| @ rms chain
# Wait: better to look at signed (M1 @ c6_sum @ ... @ c2_sum) top positive/negative conv1 filters!
print("\n=== Top 5 positive and negative conv1 filters in linear DC chain W_to_c1 for u0, u6, u9, u10, u1, u2, u3, u4, u5 ===")
for u in [0, 6, 9, 10, 1, 2, 3, 4, 5, 7, 8, 11]:
    w = W_to_c1[u]
    pos = np.argsort(-w)[:4]
    neg = np.argsort(w)[:3]
    pstr = ", ".join(f"f{i}(w={w[i]:+.0f},RGB=({c1_dc[i,0]:+.1f},{c1_dc[i,1]:+.1f},{c1_dc[i,2]:+.1f}),AC={c1_ac[i]:.1f})" for i in pos)
    print(f" u{u:2d} +: {pstr}")

# 5. Also check how each unit compares to the 3 known anchors + confirmed units in fc2_w
print("\n=== Detailed comparison of u0, u6, u9, u10 similarities to EVERY OTHER UNIT in fc2_w (and max(0,fc2_w)) ===")
fc2_p = np.maximum(0, fc2_w)
C0p = cos_mat(fc2_p)
# Known/strong roles so far: u1=Shiba?, u2=GP?, u3=Sam?, u4=Newf?, u5=Pug?, u7=Pom*, u8=WhT*, u11=Sco*
roles = {1:"Shib?", 2:"GP?", 3:"Sam?", 4:"Newf?", 5:"Pug?", 7:"Pom*", 8:"WhT*", 11:"Sco*"}
print("  u   | " + " ".join(f"u{v:2d}({roles[v]:5s})" for v in sorted(roles)))
for u in [0, 6, 9, 10]:
    print(f" u{u:2d}  | " + " ".join(f"  {C0[u,v]:+6.2f}  " for v in sorted(roles)))
print("  (positive part max(0,fc2_w)):")
for u in [0, 6, 9, 10]:
    print(f" u{u:2d}  | " + " ".join(f"  {C0p[u,v]:+6.2f}  " for v in sorted(roles)))

# 6. Check which fc1 neurons most strongly distinguish pairs inside {u0, u6, u9, u10}
print("\n=== Strongest fc1 neurons separating u0 vs u6 vs u9 vs u10 ===")
for a, b in [(0, 6), (0, 9), (6, 9), (10, 9), (10, 6), (10, 0)]:
    diff = fc2_w[a] - fc2_w[b]
    top_pos = np.argsort(-diff)[:3]
    top_neg = np.argsort(diff)[:3]
    print(f"  u{a} > u{b}: " + ", ".join(f"h{k}(u{a}={fc2_w[a,k]:+.2f},u{b}={fc2_w[b,k]:+.2f})" for k in top_pos))
    print(f"  u{b} > u{a}: " + ", ".join(f"h{k}(u{b}={fc2_w[b,k]:+.2f},u{a}={fc2_w[a,k]:+.2f})" for k in top_neg))
