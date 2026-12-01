# WHY: Complete the pure weight-space analysis of {u0, u6, u9, u10} (conv1 filter back-projection, similarity to anchored/identified units, and top discriminating fc1 neurons).
import numpy as np

fc2_w = W["fc2_w"].astype(np.float64)
fc1_w = W["fc1_w"].astype(np.float64)
c6w = W["conv6_w"].astype(np.float64)
c5w = W["conv5_w"].astype(np.float64)
c4w = W["conv4_w"].astype(np.float64)
c3w = W["conv3_w"].astype(np.float64)
c2w = W["conv2_w"].astype(np.float64)
c1w = W["conv1_w"].astype(np.float64)

M1 = fc2_w @ fc1_w
c6_sum = c6w.sum(axis=(2, 3))
c5_sum = c5w.sum(axis=(2, 3))
c4_sum_g = c4w.sum(axis=(2, 3))
c4_sum = np.eye(96)
for g in range(4):
    c4_sum[g*24:(g+1)*24, g*24:(g+1)*24] += c4_sum_g[g*24:(g+1)*24, :]
c3_sum = c3w.sum(axis=(2, 3))
c2_sum = c2w.sum(axis=(2, 3))

def cos_mat(X):
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    return Xn @ Xn.T

W_to_c1 = M1 @ c6_sum @ c5_sum @ c4_sum @ c3_sum @ c2_sum  # (12, 32)
c1_dc = c1w.sum(axis=(2, 3))  # (32, 3)
c1_ac = np.sqrt(((c1w - c1w.mean(axis=(2, 3), keepdims=True))**2).sum(axis=(1, 2, 3)))  # (32,)

print("=== Top 4 positive conv1 filters in linear DC chain W_to_c1 ===")
for u in [0, 6, 9, 10, 1, 2, 3, 4, 5, 7, 8, 11]:
    w = W_to_c1[u]
    pos = np.argsort(-w)[:4]
    pstr = ", ".join(f"f{i}(w={w[i]:+.0f},RGB=({c1_dc[i,0]:+.1f},{c1_dc[i,1]:+.1f},{c1_dc[i,2]:+.1f}),AC={c1_ac[i]:.1f})" for i in pos)
    print(f" u{u:2d} +: {pstr}")

# Unsigned RMS sensitivity from fc2 (positive weights only) back to conv1 AC vs DC filters
c6_rms = np.sqrt((c6w**2).sum(axis=(2, 3)))
c5_rms = np.sqrt((c5w**2).sum(axis=(2, 3)))
c4_rms_g = np.sqrt((c4w**2).sum(axis=(2, 3)))
c4_rms = np.eye(96)
for g in range(4):
    c4_rms[g*24:(g+1)*24, g*24:(g+1)*24] += c4_rms_g[g*24:(g+1)*24, :]
c3_rms = np.sqrt((c3w**2).sum(axis=(2, 3)))
c2_rms = np.sqrt((c2w**2).sum(axis=(2, 3)))
fc1_abs = np.abs(fc1_w)
S_rms = np.maximum(0, fc2_w) @ fc1_abs @ c6_rms @ c5_rms @ c4_rms @ c3_rms @ c2_rms  # (12, 32)
S_rms_n = S_rms / S_rms.sum(axis=1, keepdims=True)
ac_score = S_rms_n @ c1_ac
dc_score = S_rms_n @ np.linalg.norm(c1_dc, axis=1)
print("\n=== Unsigned RMS path sensitivity to conv1 AC vs DC energy ===")
for u in range(12):
    print(f" u{u:2d}: AC_wt={ac_score[u]:.4f}, DC_wt={dc_score[u]:.4f}, AC/DC={ac_score[u]/dc_score[u]:.4f}")

# Detailed similarity of u0, u6, u9, u10 to all other units
C0 = cos_mat(fc2_w)
C0p = cos_mat(np.maximum(0, fc2_w))
C1 = cos_mat(M1)
roles = {1:"Shib", 2:"GP?", 3:"Sam?", 4:"Newf", 5:"Pug", 7:"Pom*", 8:"WhT*", 11:"Sco*"}
print("\n=== Similarity of {u0, u6, u9, u10} to other 8 units ===")
hdr = "  u   | " + " ".join(f"u{v:2d}({roles[v]:4s})" for v in sorted(roles))
print("fc2_w:\n" + hdr)
for u in [0, 6, 9, 10]:
    print(f" u{u:2d}  | " + " ".join(f"  {C0[u,v]:+5.2f}  " for v in sorted(roles)))
print("max(0, fc2_w):\n" + hdr)
for u in [0, 6, 9, 10]:
    print(f" u{u:2d}  | " + " ".join(f"  {C0p[u,v]:+5.2f}  " for v in sorted(roles)))
print("fc2_w @ fc1_w:\n" + hdr)
for u in [0, 6, 9, 10]:
    print(f" u{u:2d}  | " + " ".join(f"  {C1[u,v]:+5.2f}  " for v in sorted(roles)))

# Pairwise cosine among all 12 units in M1 = fc2 @ fc1
print("\n=== Full 12x12 cosine matrix in M1 = fc2_w @ fc1_w ===")
print("     " + "".join(f"{u:6d}" for u in range(12)))
for u in range(12):
    print(f"u={u:2d} " + "".join(f"{C1[u,v]:6.2f}" for v in range(12)))

# Strongest fc1 neurons distinguishing pairs inside {u0, u6, u9, u10}
print("\n=== Strongest fc1 neurons separating pairs inside {u0, u6, u9, u10} ===")
for a, b in [(0, 6), (0, 9), (6, 9), (10, 9), (10, 6), (10, 0)]:
    diff = fc2_w[a] - fc2_w[b]
    tp = np.argsort(-diff)[:3]
    tn = np.argsort(diff)[:3]
    print(f"  u{a}>u{b}: " + ", ".join(f"h{k}({fc2_w[a,k]:+.2f} vs {fc2_w[b,k]:+.2f})" for k in tp))
    print(f"  u{b}>u{a}: " + ", ".join(f"h{k}({fc2_w[b,k]:+.2f} vs {fc2_w[a,k]:+.2f})" for k in tn))
