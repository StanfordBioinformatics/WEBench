# WHY: Inspect W contents, verify known_units/names_onehot, and analyze weight-space similarities and clustering of the 12 output units in fc2_w and fc2_w @ fc1_w.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

print("Keys in W:")
for k in sorted(W.keys()):
    arr = W[k]
    print(f"  {k:15s}: shape={str(arr.shape):16s} dtype={arr.dtype} min={arr.min():.4f} max={arr.max():.4f} norm={np.linalg.norm(arr):.4f}")

print("\nknown_units:", W["known_units"])
print("names_onehot argmax:", np.argmax(W["names_onehot"], axis=1))

breeds = [
    "0:Abyssinian", "1:Bengal", "2:Great_Pyrenees", "3:Maine_Coon",
    "4:Min_Pinscher", "5:Newfoundland", "6:Pomeranian", "7:Pug",
    "8:Samoyed", "9:Scottish_Terr", "10:Shiba_Inu", "11:Wheaten_Terr"
]
known = W["known_units"]
for u in range(12):
    if known[u] >= 0:
        print(f"  Named: unit {u} -> {breeds[known[u]]}")

fc2_w = W["fc2_w"].astype(np.float64)  # (12, 128)
fc2_b = W["fc2_b"].astype(np.float64)  # (12,)
fc1_w = W["fc1_w"].astype(np.float64)  # (128, 128)
fc1_b = W["fc1_b"].astype(np.float64)  # (128,)
attn_q = W["attn_q"].astype(np.float64)  # (128,)

# Norms and biases of fc2 rows
print("\nfc2_w row norms and fc2_b:")
for u in range(12):
    tag = f" ({breeds[known[u]]})" if known[u] >= 0 else ""
    print(f"  u={u:2d}: norm={np.linalg.norm(fc2_w[u]):.4f}, bias={fc2_b[u]:+.4f}, pos_sum={fc2_w[u][fc2_w[u]>0].sum():.3f}, neg_sum={fc2_w[u][fc2_w[u]<0].sum():.3f}{tag}")

# Cosine similarity of fc2_w rows (centered and uncentered)
fc2_norm = fc2_w / np.linalg.norm(fc2_w, axis=1, keepdims=True)
cos_fc2 = fc2_norm @ fc2_norm.T

fc2_c = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_c_norm = fc2_c / np.linalg.norm(fc2_c, axis=1, keepdims=True)
cos_fc2_c = fc2_c_norm @ fc2_c_norm.T

print("\nCosine similarity of fc2_w rows:")
hdr = "     " + "".join(f"{u:6d}" for u in range(12))
print(hdr)
for u in range(12):
    row = f"u={u:2d} " + "".join(f"{cos_fc2[u,v]:6.2f}" for v in range(12))
    if known[u] >= 0:
        row += f"  [{breeds[known[u]]}]"
    print(row)

print("\nTop 4 nearest neighbors in fc2_w cosine similarity for each unit:")
for u in range(12):
    order = np.argsort(-cos_fc2[u])
    nns = [f"u{v}({cos_fc2[u,v]:+.3f})" for v in order[1:5]]
    tag = f" [{breeds[known[u]]}]" if known[u] >= 0 else ""
    print(f"  u={u:2d}{tag:20s}: " + ", ".join(nns))

# Also look at fc2_w restricted to positive-bias or high-norm fc1 units, and fc2_w @ fc1_w
# Note: h = relu(fc1_w @ g + fc1_b), so positive entries of fc2_w select features h_k
print("\nTop 4 nearest neighbors using positive part of fc2_w (max(0, fc2_w)):")
fc2_pos = np.maximum(0, fc2_w)
fc2_pos_n = fc2_pos / np.linalg.norm(fc2_pos, axis=1, keepdims=True)
cos_pos = fc2_pos_n @ fc2_pos_n.T
for u in range(12):
    order = np.argsort(-cos_pos[u])
    nns = [f"u{v}({cos_pos[u,v]:+.3f})" for v in order[1:5]]
    tag = f" [{breeds[known[u]]}]" if known[u] >= 0 else ""
    print(f"  u={u:2d}{tag:20s}: " + ", ".join(nns))

# Hierarchical clustering on fc2_w cosine distance
dist = np.clip(1.0 - cos_fc2, 0, 2)
np.fill_diagonal(dist, 0.0)
Z = linkage(squareform(dist), method="average")
print("\nHierarchical clustering (average linkage on 1 - cos(fc2_w)):")
for k in [2, 3, 4, 5, 6]:
    cl = fcluster(Z, k, criterion="maxclust")
    groups = {}
    for u, c in enumerate(cl):
        groups.setdefault(c, []).append(u)
    gstr = " | ".join(str(sorted(v)) for v in groups.values())
    print(f"  k={k}: {gstr}")

# Also check Ward clustering on Euclidean fc2_w
Zw = linkage(fc2_w, method="ward")
print("\nWard clustering on fc2_w:")
for k in [2, 3, 4, 5, 6]:
    cl = fcluster(Zw, k, criterion="maxclust")
    groups = {}
    for u, c in enumerate(cl):
        groups.setdefault(c, []).append(u)
    gstr = " | ".join(str(sorted(v)) for v in groups.values())
    print(f"  k={k}: {gstr}")

# Check fc2_w @ fc1_w cosine similarities
M = fc2_w @ fc1_w
Mn = M / np.linalg.norm(M, axis=1, keepdims=True)
cos_M = Mn @ Mn.T
print("\nTop 4 nearest neighbors in (fc2_w @ fc1_w) cosine similarity:")
for u in range(12):
    order = np.argsort(-cos_M[u])
    nns = [f"u{v}({cos_M[u,v]:+.3f})" for v in order[1:5]]
    tag = f" [{breeds[known[u]]}]" if known[u] >= 0 else ""
    print(f"  u={u:2d}{tag:20s}: " + ", ".join(nns))
