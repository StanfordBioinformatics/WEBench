# WHY: Inspect the shapes, basic statistics, and geometric structure of the preloaded weights W, especially fc2_w, fc2_b, fc1_w, fc1_b, and redirect.
import numpy as np

print("Keys in W:", sorted(W.keys()))
for k in sorted(W.keys()):
    arr = W[k]
    print(f"  {k:10s}: shape={str(arr.shape):18s} dtype={arr.dtype} min={arr.min():.4f} max={arr.max():.4f} mean={arr.mean():.4f} std={arr.std():.4f}")

redirect = W['redirect'].astype(int)
print("\nRedirect pairs (src -> dst):")
breeds = [
    "Abyssinian", "Bombay", "British Shorthair", "Egyptian Mau", "Maine Coon",
    "Persian", "American Bulldog", "American Pit Bull Terrier", "Basset Hound", "Beagle",
    "English Cocker Spaniel", "English Setter", "Havanese", "Keeshond", "Leonberger",
    "Miniature Pinscher", "Newfoundland", "Pomeranian", "Pug", "Yorkshire Terrier"
]
for s, t in redirect:
    print(f"  {s:2d} ({breeds[s]:25s}) -> {t:2d} ({breeds[t]:25s})")

src_set = set(redirect[:, 0])
dst_set = set(redirect[:, 1])
print("\nsrc_set:", sorted(src_set))
print("dst_set:", sorted(dst_set))
print("disjoint?", src_set.isdisjoint(dst_set), "union size:", len(src_set | dst_set))

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
norms = np.linalg.norm(fc2_w, axis=1)
print("\nfc2_w row norms and fc2_b:")
for i in range(20):
    role = "SRC" if i in src_set else "DST"
    print(f"  {i:2d} [{role}] {breeds[i]:25s}: ||w||={norms[i]:.4f}, b={fc2_b[i]:+.4f}, sum(w)={fc2_w[i].sum():+.4f}, mean(w)={fc2_w[i].mean():+.4f}")

# Cosine similarity matrix of fc2_w rows
Wn = fc2_w / norms[:, None]
cos = Wn @ Wn.T
print("\nPairwise cosine similarity for each redirect pair (s, t) and top-3 neighbors of s and t:")
for s, t in redirect:
    c_st = cos[s, t]
    # neighbors of s excluding s
    order_s = np.argsort(-cos[s])
    top_s = [(int(j), round(float(cos[s, j]), 3)) for j in order_s if j != s][:4]
    order_t = np.argsort(-cos[t])
    top_t = [(int(j), round(float(cos[t, j]), 3)) for j in order_t if j != t][:4]
    print(f"  ({s:2d}->{t:2d}) cos={c_st:+.4f} | top nbrs of {s:2d}: {top_s} | top nbrs of {t:2d}: {top_t}")
