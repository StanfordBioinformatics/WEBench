# WHY: Inspect the shapes, norms, biases, pairwise cosine similarities, and spectral structure of fc2, fc1, and redirect pairs.
import numpy as np

print("Keys in W:", {k: (v.shape, v.dtype) for k, v in W.items()})

breeds = [
    "Abyssinian", "Bengal", "Birman", "Bombay", "Egyptian Mau",
    "Maine Coon", "Persian", "Ragdoll", "Russian Blue", "Siamese",
    "Beagle", "English Cocker Spaniel", "English Setter", "German Shorthaired Pointer",
    "Great Pyrenees", "Havanese", "Miniature Pinscher", "Pug",
    "Samoyed", "Yorkshire Terrier"
]

redirect = W["redirect"].astype(int)
print("\nRedirect pairs (src -> dst):")
for r, t in redirect:
    print(f"  {r:2d} ({breeds[r]:26s}) -> {t:2d} ({breeds[t]:26s})")

fc2_w = W["fc2_w"].astype(np.float64)
fc2_b = W["fc2_b"].astype(np.float64)
fc1_w = W["fc1_w"].astype(np.float64)
fc1_b = W["fc1_b"].astype(np.float64)

print("\nfc2_w stats: min={:.4f}, max={:.4f}, mean={:.4f}, std={:.4f}".format(
    fc2_w.min(), fc2_w.max(), fc2_w.mean(), fc2_w.std()))
print("fc2_w row-mean norm:", np.linalg.norm(fc2_w.mean(axis=0)),
      "mean row norm:", np.mean(np.linalg.norm(fc2_w, axis=1)))
print("fc2_b stats: min={:.4f}, max={:.4f}, mean={:.4f}, std={:.4f}".format(
    fc2_b.min(), fc2_b.max(), fc2_b.mean(), fc2_b.std()))

# Center fc2_w across rows (since softmax is invariant to adding same vector to all rows)
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
fc2_bc = fc2_b - fc2_b.mean()

norms = np.linalg.norm(fc2_w, axis=1)
norms_c = np.linalg.norm(fc2_wc, axis=1)

print("\nPer-class fc2 row norms and biases:")
for i in range(20):
    tag = "R" if i in redirect[:, 0] else "T"
    print(f"  {i:2d} [{tag}] {breeds[i]:26s}: ||w||={norms[i]:.4f}, ||wc||={norms_c[i]:.4f}, b={fc2_b[i]:+.4f}, bc={fc2_bc[i]:+.4f}, pos_frac={(fc2_w[i]>0).mean():.2f}")

# Cosine similarities between all pairs (raw and row-centered)
cos_raw = (fc2_w @ fc2_w.T) / np.outer(norms, norms)
cos_c = (fc2_wc @ fc2_wc.T) / np.outer(norms_c, norms_c)

print("\nPairwise cosine similarity for each redirect pair (r, t), plus top-3 neighbors of r and t (centered):")
for r, t in redirect:
    # top 3 neighbors of r (excluding r)
    nbrs_r = np.argsort(-cos_c[r])
    nbrs_r = [j for j in nbrs_r if j != r][:4]
    nbrs_t = np.argsort(-cos_c[t])
    nbrs_t = [j for j in nbrs_t if j != t][:4]
    r_str = ", ".join(f"{j}({cos_c[r,j]:+.3f})" for j in nbrs_r)
    t_str = ", ".join(f"{j}({cos_c[t,j]:+.3f})" for j in nbrs_t)
    print(f"  Pair ({r:2d}->{t:2d}): cos_raw={cos_raw[r,t]:+.4f}, cos_c={cos_c[r,t]:+.4f} | ||w_r+w_t||={np.linalg.norm(fc2_wc[r]+fc2_wc[t]):.4f} | r nbrs: {r_str} | t nbrs: {t_str}")

# SVD of fc2_w, fc2_wc, fc1_w
s_fc2 = np.linalg.svd(fc2_w, compute_uv=False)
s_fc2c = np.linalg.svd(fc2_wc, compute_uv=False)
s_fc1 = np.linalg.svd(fc1_w, compute_uv=False)
print("\nSingular values of fc2_w:", np.round(s_fc2, 3))
print("Singular values of fc2_wc:", np.round(s_fc2c, 3))
print("Top 25 singular values of fc1_w:", np.round(s_fc1[:25], 3))
print("Bottom 25 singular values of fc1_w:", np.round(s_fc1[-25:], 3))
print("fc1_b stats: min={:.4f}, max={:.4f}, mean={:.4f}, std={:.4f}, neg_frac={:.2f}".format(
    fc1_b.min(), fc1_b.max(), fc1_b.mean(), fc1_b.std(), (fc1_b < 0).mean()))
