# WHY: Analyze weight-space similarities, SVD, clustering of the 12 output units, and linear channel/color/frequency weight compositions from conv1..conv6 through fc1/fc2 (strictly weight-tensor operations).
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

breeds = [
    "0:Abyssinian", "1:Bengal", "2:Great_Pyrenees", "3:Maine_Coon",
    "4:Min_Pinscher", "5:Newfoundland", "6:Pomeranian", "7:Pug",
    "8:Samoyed", "9:Scottish_Terr", "10:Shiba_Inu", "11:Wheaten_Terr"
]
known = W["known_units"].astype(int)
for u in range(12):
    if known[u] >= 0:
        print(f"  Named: unit {u} -> {breeds[known[u]]}")

fc2_w = W["fc2_w"].astype(np.float64)  # (12, 128)
fc2_b = W["fc2_b"].astype(np.float64)  # (12,)
fc1_w = W["fc1_w"].astype(np.float64)  # (128, 128)
fc1_b = W["fc1_b"].astype(np.float64)  # (128,)
attn_q = W["attn_q"].astype(np.float64)  # (128,)

print("\nfc2_w row norms and fc2_b:")
for u in range(12):
    tag = f" ({breeds[known[u]]})" if known[u] >= 0 else ""
    print(f"  u={u:2d}: norm={np.linalg.norm(fc2_w[u]):.4f}, bias={fc2_b[u]:+.4f}, pos={fc2_w[u][fc2_w[u]>0].sum():.3f}, neg={fc2_w[u][fc2_w[u]<0].sum():.3f}{tag}")

fc2_norm = fc2_w / np.linalg.norm(fc2_w, axis=1, keepdims=True)
cos_fc2 = fc2_norm @ fc2_norm.T

print("\nCosine similarity of fc2_w rows:")
print("     " + "".join(f"{u:6d}" for u in range(12)))
for u in range(12):
    row = f"u={u:2d} " + "".join(f"{cos_fc2[u,v]:6.2f}" for v in range(12))
    if known[u] >= 0:
        row += f"  [{breeds[known[u]]}]"
    print(row)

print("\nTop 4 nearest neighbors in fc2_w cosine similarity:")
for u in range(12):
    order = np.argsort(-cos_fc2[u])
    nns = [f"u{v}({cos_fc2[u,v]:+.3f})" for v in order[1:5]]
    tag = f" [{breeds[known[u]]}]" if known[u] >= 0 else ""
    print(f"  u={u:2d}{tag:20s}: " + ", ".join(nns))

fc2_pos = np.maximum(0, fc2_w)
fc2_pos_n = fc2_pos / np.linalg.norm(fc2_pos, axis=1, keepdims=True)
cos_pos = fc2_pos_n @ fc2_pos_n.T
print("\nTop 4 nearest neighbors using positive part max(0, fc2_w):")
for u in range(12):
    order = np.argsort(-cos_pos[u])
    nns = [f"u{v}({cos_pos[u,v]:+.3f})" for v in order[1:5]]
    tag = f" [{breeds[known[u]]}]" if known[u] >= 0 else ""
    print(f"  u={u:2d}{tag:20s}: " + ", ".join(nns))

# SVD of centered fc2_w
fc2_c = fc2_w - fc2_w.mean(axis=0, keepdims=True)
U, Svals, Vt = np.linalg.svd(fc2_c, full_matrices=False)
print("\nSingular values of centered fc2_w:", np.round(Svals, 3))
print("Top 5 PCs of centered fc2_w:")
print("  u    PC1     PC2     PC3     PC4     PC5")
for u in range(12):
    coords = U[u, :5] * Svals[:5]
    tag = f"  [{breeds[known[u]]}]" if known[u] >= 0 else ""
    print(f" {u:2d} " + " ".join(f"{c:+7.3f}" for c in coords) + tag)

# Hierarchical clustering on fc2_w
dist = np.clip(1.0 - cos_fc2, 0, 2)
np.fill_diagonal(dist, 0.0)
for method in ["average", "complete", "ward"]:
    Z = linkage(fc2_w, method="ward") if method == "ward" else linkage(squareform(dist), method=method)
    print(f"\nClustering ({method}):")
    for k in [2, 3, 4, 5]:
        cl = fcluster(Z, k, criterion="maxclust")
        groups = {}
        for u, c in enumerate(cl):
            groups.setdefault(c, []).append(u)
        gstr = " | ".join(str(sorted(v)) for v in groups.values())
        print(f"  k={k}: {gstr}")

# Check (fc2_w @ fc1_w) similarities
M = fc2_w @ fc1_w  # (12, 128)
Mn = M / np.linalg.norm(M, axis=1, keepdims=True)
cos_M = Mn @ Mn.T
print("\nTop 4 nearest neighbors in (fc2_w @ fc1_w) cosine similarity:")
for u in range(12):
    order = np.argsort(-cos_M[u])
    nns = [f"u{v}({cos_M[u,v]:+.3f})" for v in order[1:5]]
    tag = f" [{breeds[known[u]]}]" if known[u] >= 0 else ""
    print(f"  u={u:2d}{tag:20s}: " + ", ".join(nns))

# Alignment with attn_q
print("\nDot product of (fc2_w @ fc1_w) with attn_q:")
dots_q = M @ attn_q
for u in range(12):
    tag = f" [{breeds[known[u]]}]" if known[u] >= 0 else ""
    print(f"  u={u:2d}: M@q={dots_q[u]:+.4f}, cos={dots_q[u]/(np.linalg.norm(M[u])*np.linalg.norm(attn_q)):+.4f}{tag}")

# Linear DC composition through conv1..conv6 (strictly weight tensor product)
# Note: conv4 is 4 groups with residual I + conv4
c1 = W["conv1_w"].sum(axis=(2, 3))  # (32, 3)
c2 = W["conv2_w"].sum(axis=(2, 3))  # (64, 32)
c3 = W["conv3_w"].sum(axis=(2, 3))  # (96, 64)
c4_g = W["conv4_w"].sum(axis=(2, 3))  # (96, 24)
c4 = np.eye(96)
for g in range(4):
    c4[g*24:(g+1)*24, g*24:(g+1)*24] += c4_g[g*24:(g+1)*24, :]
c5 = W["conv5_w"].sum(axis=(2, 3))  # (128, 96)
c6 = W["conv6_w"].sum(axis=(2, 3))  # (128, 128)

dc_chain = fc2_w @ fc1_w @ c6 @ c5 @ c4 @ c3 @ c2 @ c1  # (12, 3)
print("\nLinear DC weight-product (fc2 @ fc1 @ c6 @ c5 @ (I+c4) @ c3 @ c2 @ c1) [R, G, B]:")
for u in range(12):
    r, g, b = dc_chain[u]
    tag = f" [{breeds[known[u]]}]" if known[u] >= 0 else ""
    print(f"  u={u:2d}: R={r:+9.2f} G={g:+9.2f} B={b:+9.2f}  sum={r+g+b:+9.2f}{tag}")

# Inspect conv1 filter RGB and spatial stats
print("\nconv1_w filter summary (idx, bias, R_sum, G_sum, B_sum, DC_norm, AC_norm):")
c1w = W["conv1_w"]
c1b = W["conv1_b"]
for i in range(32):
    dc = c1w[i].sum(axis=(1, 2))
    ac = c1w[i] - c1w[i].mean(axis=(1, 2), keepdims=True)
    print(f"  f{i:2d}: b={c1b[i]:+.3f} RGB=({dc[0]:+6.2f},{dc[1]:+6.2f},{dc[2]:+6.2f}) |DC|={np.linalg.norm(dc):5.2f} |AC|={np.linalg.norm(ac):5.2f}")
