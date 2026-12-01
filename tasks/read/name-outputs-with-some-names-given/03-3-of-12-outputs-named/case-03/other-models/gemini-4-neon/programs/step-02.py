# WHY: Analyze head weight geometry (fc2_w, fc1_w, attn_q), cluster the 12 units, and examine conv1 RGB/spatial filters and linear weight-only pathways to the 12 output units
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist

known = W['known_units'].astype(int)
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

fc2_w = W['fc2_w']  # (12, 128)
fc2_b = W['fc2_b']  # (12,)
fc1_w = W['fc1_w']  # (128, 128)
fc1_b = W['fc1_b']  # (128,)
attn_q = W['attn_q']  # (128,)

norms = np.linalg.norm(fc2_w, axis=1)
print("fc2_w row norms and biases:")
for u in range(12):
    tag = f" [KNOWN: {breeds[known[u]]}]" if known[u] >= 0 else ""
    print(f"  unit {u:2d}: norm={norms[u]:.4f}, bias={fc2_b[u]:+.4f}{tag}")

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

print("\nTop-4 nearest neighbors (raw cosine in fc2_w):")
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
print("\nTop-4 nearest neighbors in fc2_w @ fc1_w (g-space):")
for u in range(12):
    order = np.argsort(-cos_g[u])
    nns = [(int(v), float(cos_g[u, v])) for v in order if v != u][:4]
    tag = f" [{breeds[known[u]]}]" if known[u] >= 0 else ""
    nn_str = ", ".join(f"u{v}({s:+.3f})" for v, s in nns)
    print(f"  u{u:2d}{tag:32s}: {nn_str}")

# Also check positive-only part of fc2_w (shared positive features in h >= 0!)
fc2_pos = np.maximum(fc2_w, 0)
fc2_pos_n = fc2_pos / np.linalg.norm(fc2_pos, axis=1, keepdims=True)
cos_pos = fc2_pos_n @ fc2_pos_n.T
print("\nTop-4 nearest neighbors in max(fc2_w, 0) (shared positive h features):")
for u in range(12):
    order = np.argsort(-cos_pos[u])
    nns = [(int(v), float(cos_pos[u, v])) for v in order if v != u][:4]
    tag = f" [{breeds[known[u]]}]" if known[u] >= 0 else ""
    nn_str = ", ".join(f"u{v}({s:+.3f})" for v, s in nns)
    print(f"  u{u:2d}{tag:32s}: {nn_str}")

# Hierarchical clustering on fc2_w (raw cosine and positive cosine)
for name, mat in [("fc2_w raw", fc2_normed), ("fc2_w pos", fc2_pos_n), ("eff_g", eff_g_normed)]:
    dists = pdist(mat, metric='cosine')
    Z = linkage(dists, method='average')
    print(f"\n=== Average-linkage cosine clusters on {name} ===")
    for k in [2, 3, 4]:
        cl = fcluster(Z, k, criterion='maxclust')
        groups = {}
        for u, c in enumerate(cl):
            groups.setdefault(int(c), []).append(u)
        print(f"  k={k}:")
        for c, members in sorted(groups.items()):
            m_str = ", ".join(f"u{u}" + (f"({breeds[known[u]].split(': ')[1]})" if known[u]>=0 else "") for u in members)
            print(f"    cluster {c}: {m_str}")

# PCA of fc2_w
U, S_vals, Vt = np.linalg.svd(fc2_centered, full_matrices=False)
print("\nfc2_w singular values:", np.round(S_vals, 3))
print("Explained variance ratio:", np.round(S_vals**2 / np.sum(S_vals**2), 3))
print("\nTop 4 PCs of fc2_w:")
for u in range(12):
    tag = f" [{breeds[known[u]].split(': ')[1]}]" if known[u] >= 0 else ""
    pcs = " ".join(f"{U[u, k]*S_vals[k]:+.3f}" for k in range(4))
    print(f"  u{u:2d}{tag:28s}: {pcs}")
