# WHY: Inspect M_eff = fc2_w @ fc1_w similarities, alignment of fc2_w with fc1_w singular vectors, and positive/negative weight decomposition.
import numpy as np

fc2_w = W["fc2_w"]   # (12, 128)
fc2_b = W["fc2_b"]   # (12,)
fc1_w = W["fc1_w"]   # (128, 128)
fc1_b = W["fc1_b"]   # (128,)

groups = {"A": [0, 1, 5, 11], "B": [2, 3, 7, 8], "C": [4, 6, 9, 10]}
order = groups["A"] + groups["B"] + groups["C"]

M_eff = fc2_w @ fc1_w  # (12, 128)

def print_cos_matrix(mat, title):
    print(f"\n=== {title} ===")
    n = mat / np.linalg.norm(mat, axis=1, keepdims=True)
    cos = n @ n.T
    print("     " + " ".join(f"{i:6d}" for i in order))
    for i in order:
        print(f"{i:3d}: " + " ".join(f"{cos[i, j]:+6.3f}" for j in order))

print_cos_matrix(M_eff, "M_eff = fc2_w @ fc1_w cosine similarity")
print_cos_matrix(M_eff - M_eff.mean(axis=0, keepdims=True), "M_eff column-centered cosine similarity")

# Decompose fc2_w into positive and negative entries (pure weight decomposition)
fc2_pos = np.maximum(fc2_w, 0)
fc2_neg = np.minimum(fc2_w, 0)
M_pos = fc2_pos @ fc1_w
M_neg = fc2_neg @ fc1_w

print("\n=== Norms & means of M_pos = fc2_w_+ @ fc1_w and M_neg = fc2_w_- @ fc1_w ===")
print(f"{'cls':>3s} {'grp':>3s} {'|M_pos|':>8s} {'M_pos_m':>8s} {'|M_neg|':>8s} {'M_neg_m':>8s} {'cos(p,-n)':>10s} {'|fc2+|':>8s} {'|fc2-|':>8s} {'ratio+/-':>8s}")
for gname, idxs in groups.items():
    for c in idxs:
        np_ = np.linalg.norm(M_pos[c])
        nn_ = np.linalg.norm(M_neg[c])
        cpn = np.dot(M_pos[c], -M_neg[c]) / (np_ * nn_)
        fp = np.linalg.norm(fc2_pos[c])
        fn = np.linalg.norm(fc2_neg[c])
        print(f"{c:3d} {gname:>3s} {np_:8.4f} {M_pos[c].mean():+8.4f} {nn_:8.4f} {M_neg[c].mean():+8.4f} {cpn:+10.4f} {fp:8.4f} {fn:8.4f} {fp/fn:8.4f}")

# SVD of fc1_w: project fc2_w onto U1[:, :10]
U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
proj = fc2_w @ U1[:, :10]  # (12, 10)
proj_scaled = proj * S1[:10] # contribution to M_eff along each Vt1[k]

print("\n=== fc2_w @ U1[:, :8] (alignment of each class with top 8 left singular vectors of fc1_w) ===")
print("S1[:8] =", np.round(S1[:8], 3))
print("U1_mean[:8] =", np.round(U1[:, :8].mean(axis=0), 3))
print("Vt1_mean[:8] =", np.round(Vt1[:8, :].mean(axis=1), 3))
print("cls grp | " + " ".join(f"{'u'+str(k):>7s}" for k in range(8)) + " | top8_norm_frac")
for gname, idxs in groups.items():
    for c in idxs:
        frac = np.linalg.norm(proj[c, :8]) / np.linalg.norm(fc2_w[c])
        print(f"{c:3d}  {gname}  | " + " ".join(f"{proj[c, k]:+7.4f}" for k in range(8)) + f" | {frac:6.3f}")

print("\n=== Contribution of top 8 singular modes to M_eff: (fc2_w @ U1[:, :8]) * S1[:8] ===")
print("cls grp | " + " ".join(f"{'s*u'+str(k):>7s}" for k in range(8)) + " | top8_Meff_frac")
for gname, idxs in groups.items():
    for c in idxs:
        frac = np.linalg.norm(proj_scaled[c, :8]) / np.linalg.norm(M_eff[c])
        print(f"{c:3d}  {gname}  | " + " ".join(f"{proj_scaled[c, k]:+7.4f}" for k in range(8)) + f" | {frac:6.3f}")

# Check alignment of Vt1[:8] with ones, conv6_b, attn_q
ones = np.ones(128) / np.sqrt(128)
aq = W["attn_q"] / np.linalg.norm(W["attn_q"])
c6b = W["conv6_b"] / np.linalg.norm(W["conv6_b"])
print("\n=== Alignment of top 8 right singular vectors Vt1[:8] of fc1_w with ones, attn_q, conv6_b ===")
for k in range(8):
    print(f"  k={k} (S={S1[k]:.3f}): dot(ones)={np.dot(Vt1[k], ones):+.4f}  dot(attn_q)={np.dot(Vt1[k], aq):+.4f}  dot(conv6_b)={np.dot(Vt1[k], c6b):+.4f}")
