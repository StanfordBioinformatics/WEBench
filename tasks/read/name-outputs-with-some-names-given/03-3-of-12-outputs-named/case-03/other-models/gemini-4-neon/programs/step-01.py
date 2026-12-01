# WHY: Inspect preloaded weights W, verify known_units/names_onehot, and analyze head weight geometry (norms, biases, cosine similarity, distances, clustering)
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist, squareform

print("Keys in W:", sorted(W.keys()))
for k in sorted(W.keys()):
    arr = W[k]
    print(f"  {k:15s} shape={str(arr.shape):18s} dtype={arr.dtype} min={arr.min():.4f} max={arr.max():.4f} std={arr.std():.4f}")

known = W['known_units']
print("\nknown_units:", known)
breeds = [
    "0: American Bulldog",
    "1: American Pit Bull Terrier",
    "2: Beagle",
    "3: Birman",
    "4: English Setter",
    "5: Havanese",
    "6: Pomeranian",
    "7: Ragdoll",
    "8: Saint Bernard",
    "9: Shiba Inu",
    "10: Siamese",
    "11: Wheaten Terrier",
]
for u, j in enumerate(known):
    if j >= 0:
        print(f"  KNOWN: unit {u} -> {breeds[j]}")

fc2_w = W['fc2_w']  # (12, 128)
fc2_b = W['fc2_b']  # (12,)
fc1_w = W['fc1_w']  # (128, 128)
fc1_b = W['fc1_b']  # (128,)
attn_q = W['attn_q']  # (128,)

norms = np.linalg.norm(fc2_w, axis=1)
print("\nfc2_w row norms and biases:")
for u in range(12):
    tag = f" [KNOWN: {breeds[known[u]]}]" if known[u] >= 0 else ""
    print(f"  unit {u:2d}: norm={norms[u]:.4f}, bias={fc2_b[u]:+.4f}{tag}")

# Cosine similarity of fc2_w rows (raw and centered across units)
fc2_normed = fc2_w / norms[:, None]
cos_raw = fc2_normed @ fc2_normed.T

fc2_centered = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_c_normed = fc2_centered / np.linalg.norm(fc2_centered, axis=1, keepdims=True)
cos_cen = fc2_c_normed @ fc2_c_normed.T

print("\nfc2_w raw cosine similarity:")
hdr = "     " + " ".join(f"u{u:2d}  " for u in range(12))
print(hdr)
for u in range(12):
    row = " ".join(f"{cos_raw[u, v]:+.2f}" for v in range(12))
    print(f"u{u:2d}: {row}")

print("\nfc2_w centered cosine similarity:")
print(hdr)
for u in range(12):
    row = " ".join(f"{cos_cen[u, v]:+.2f}" for v in range(12))
    print(f"u{u:2d}: {row}")

# Nearest neighbors in fc2_w
print("\nTop-3 nearest neighbors (raw cosine) for each unit:")
for u in range(12):
    order = np.argsort(-cos_raw[u])
    nns = [(int(v), float(cos_raw[u, v])) for v in order if v != u][:4]
    tag = f" [{breeds[known[u]]}]" if known[u] >= 0 else ""
    nn_str = ", ".join(f"u{v}({s:+.3f})" for v, s in nns)
    print(f"  u{u:2d}{tag:32s}: {nn_str}")

# Also compute effective linear map fc2_w @ fc1_w (12, 128) in g-space
eff_g = fc2_w @ fc1_w
eff_g_normed = eff_g / np.linalg.norm(eff_g, axis=1, keepdims=True)
cos_g = eff_g_normed @ eff_g_normed.T
print("\nTop-3 nearest neighbors in fc2_w @ fc1_w (g-space):")
for u in range(12):
    order = np.argsort(-cos_g[u])
    nns = [(int(v), float(cos_g[u, v])) for v in order if v != u][:4]
    tag = f" [{breeds[known[u]]}]" if known[u] >= 0 else ""
    nn_str = ", ".join(f"u{v}({s:+.3f})" for v, s in nns)
    print(f"  u{u:2d}{tag:32s}: {nn_str}")

# Hierarchical clustering on fc2_w (cosine distance)
dists = pdist(fc2_w, metric='cosine')
Z = linkage(dists, method='average')
for k in [2, 3, 4, 5]:
    cl = fcluster(Z, k, criterion='maxclust')
    groups = {}
    for u, c in enumerate(cl):
        groups.setdefault(int(c), []).append(u)
    print(f"\nAverage-linkage cosine clusters (k={k}):")
    for c, members in sorted(groups.items()):
        m_str = ", ".join(f"u{u}" + (f"({breeds[known[u]].split(': ')[1]})" if known[u]>=0 else "") for u in members)
        print(f"  cluster {c}: {m_str}")

# Also check Ward clustering on normalized fc2_w
Z_ward = linkage(fc2_normed, method='ward')
for k in [2, 3, 4]:
    cl = fcluster(Z_ward, k, criterion='maxclust')
    groups = {}
    for u, c in enumerate(cl):
        groups.setdefault(int(c), []).append(u)
    print(f"\nWard normalized-fc2_w clusters (k={k}):")
    for c, members in sorted(groups.items()):
        m_str = ", ".join(f"u{u}" + (f"({breeds[known[u]].split(': ')[1]})" if known[u]>=0 else "") for u in members)
        print(f"  cluster {c}: {m_str}")
