# WHY: Inspect W arrays, verify known_units, and analyze similarity/clustering structure of the 12 output units from fc2/fc1 weights.
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

print("Keys in W:")
for k in sorted(W.keys()):
    arr = W[k]
    print(f"  {k:15s} shape={str(arr.shape):18s} dtype={arr.dtype} min={arr.min():.4f} max={arr.max():.4f} std={arr.std():.4f}")

breeds = [
    "0:Birman", "1:British_SH", "2:Egyptian_Mau", "3:GSP",
    "4:Leonberger", "5:Pomeranian", "6:Ragdoll", "7:Russian_Blue",
    "8:Shiba_Inu", "9:Siamese", "10:Staffie", "11:Wheaten_Terr"
]
print("\nknown_units:", W["known_units"])
for u, j in enumerate(W["known_units"]):
    if j >= 0:
        print(f"  Unit {u:2d} -> {breeds[int(j)]}")

fc2_w = W["fc2_w"]  # (12, 128)
fc2_b = W["fc2_b"]  # (12,)
fc1_w = W["fc1_w"]  # (128, 128)
fc1_b = W["fc1_b"]  # (128,)
attn_q = W["attn_q"]  # (128,)

norms = np.linalg.norm(fc2_w, axis=1)
print("\nfc2_w row norms and fc2_b:")
for u in range(12):
    tag = f" ({breeds[int(W['known_units'][u])]})" if W["known_units"][u] >= 0 else ""
    print(f"  u={u:2d}: ||w||={norms[u]:.4f}, mean={fc2_w[u].mean():+.4f}, b={fc2_b[u]:+.4f}{tag}")

# Cosine similarity of fc2_w rows (raw and mean-centered across units)
fc2_normed = fc2_w / norms[:, None]
cos_raw = fc2_normed @ fc2_normed.T

fc2_c = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_c_normed = fc2_c / np.linalg.norm(fc2_c, axis=1, keepdims=True)
cos_centered = fc2_c_normed @ fc2_c_normed.T

print("\nCosine similarity of fc2_w rows (raw):")
header = "     " + " ".join(f"{u:6d}" for u in range(12))
print(header)
for u in range(12):
    row = " ".join(f"{cos_raw[u, v]:+6.2f}" for v in range(12))
    print(f"u={u:2d}: {row}")

print("\nCosine similarity of fc2_w rows (mean-centered across the 12 units):")
print(header)
for u in range(12):
    row = " ".join(f"{cos_centered[u, v]:+6.2f}" for v in range(12))
    print(f"u={u:2d}: {row}")

# Also cosine similarity of positive part of fc2_w (shared active h-features!)
fc2_pos = np.maximum(fc2_w, 0.0)
fc2_pos_n = fc2_pos / (np.linalg.norm(fc2_pos, axis=1, keepdims=True) + 1e-12)
cos_pos = fc2_pos_n @ fc2_pos_n.T
print("\nCosine similarity of max(fc2_w, 0) (shared excitatory h-features):")
print(header)
for u in range(12):
    row = " ".join(f"{cos_pos[u, v]:+6.2f}" for v in range(12))
    print(f"u={u:2d}: {row}")

# Also composed fc2_w @ fc1_w (linearized path to g)
M = fc2_w @ fc1_w  # (12, 128)
M_c = M - M.mean(axis=0, keepdims=True)
M_cn = M_c / np.linalg.norm(M_c, axis=1, keepdims=True)
cos_M = M_cn @ M_cn.T
print("\nCosine similarity of mean-centered (fc2_w @ fc1_w):")
print(header)
for u in range(12):
    row = " ".join(f"{cos_M[u, v]:+6.2f}" for v in range(12))
    print(f"u={u:2d}: {row}")

# SVD of centered fc2_w
U, S_val, Vt = np.linalg.svd(fc2_c, full_matrices=False)
print("\nSingular values of centered fc2_w:", np.round(S_val, 3))
print("Top 5 PCs of centered fc2_w:")
for u in range(12):
    tag = f" <- {breeds[int(W['known_units'][u])]}" if W["known_units"][u] >= 0 else ""
    coords = " ".join(f"{U[u, k]*S_val[k]:+6.2f}" for k in range(5))
    print(f"  u={u:2d}: {coords}{tag}")

# Hierarchical clustering on 1 - cos_raw and 1 - cos_pos
for name, sim in [("cos_raw", cos_raw), ("cos_pos", cos_pos), ("cos_M", cos_M)]:
    dist = np.clip(1.0 - sim, 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)
    Z = linkage(squareform(dist), method="average")
    print(f"\nAverage-linkage clusters for {name}:")
    for k in [2, 4]:
        lbls = fcluster(Z, t=k, criterion="maxclust")
        groups = {c: [int(u) for u in range(12) if lbls[u] == c] for c in sorted(set(lbls))}
        print(f"  k={k}: {groups}")
