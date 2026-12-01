# WHY: Inspect shapes, statistics, norms, and pairwise relationships of the given weights W (especially fc2, fc1, and trunk layers) to understand the classifier's representation and how the paired breeds behave in weight space.
import numpy as np

print("Keys in W:", list(W.keys()))
for k, v in W.items():
    print(f"{k:10s} shape={str(v.shape):16s} dtype={v.dtype} min={v.min():8.4f} max={v.max():8.4f} mean={v.mean():8.4f} std={v.std():8.4f} norm={np.linalg.norm(v):8.4f}")

breeds = [
    "0 Abyssinian", "1 Bengal", "2 Birman", "3 Bombay", "4 Ragdoll",
    "5 Russian Blue", "6 American Bulldog", "7 American Pit Bull Terrier",
    "8 Boxer", "9 English Cocker Spaniel", "10 English Setter", "11 Havanese",
    "12 Keeshond", "13 Leonberger", "14 Miniature Pinscher", "15 Newfoundland",
    "16 Pug", "17 Samoyed", "18 Staffordshire Bull Terrier", "19 Yorkshire Terrier"
]
pairs = [
    (6, 8),   # class 0: American Bulldog, Boxer
    (13, 15), # class 1: Leonberger, Newfoundland
    (7, 18),  # class 2: American Pit Bull Terrier, Staffordshire Bull Terrier
    (2, 4),   # class 3: Birman, Ragdoll
    (12, 17), # class 4: Keeshond, Samoyed
    (11, 19), # class 5: Havanese, Yorkshire Terrier
    (14, 16), # class 6: Miniature Pinscher, Pug
    (3, 5),   # class 7: Bombay, Russian Blue
    (9, 10),  # class 8: English Cocker Spaniel, English Setter
    (0, 1),   # class 9: Abyssinian, Bengal
]

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']

print("\n--- fc2 row norms and biases ---")
norms = np.linalg.norm(fc2_w, axis=1)
for i in range(20):
    print(f"{breeds[i]:30s} |w|={norms[i]:.4f}  b={fc2_b[i]:+.4f}  mean(w)={fc2_w[i].mean():+.4f}  min={fc2_w[i].min():+.4f} max={fc2_w[i].max():+.4f}")

print("\n--- fc2 cosine similarities for target pairs ---")
cos = (fc2_w @ fc2_w.T) / (norms[:, None] * norms[None, :])
dot = fc2_w @ fc2_w.T
for c, (a, b) in enumerate(pairs):
    # Also find top-3 most similar breeds to a and b
    top_a = np.argsort(-cos[a])
    top_a = [x for x in top_a if x != a][:3]
    top_b = np.argsort(-cos[b])
    top_b = [x for x in top_b if x != b][:3]
    print(f"Class {c}: ({a:2d},{b:2d}) cos={cos[a,b]:+.4f} dot={dot[a,b]:+.4f} |w_a|={norms[a]:.4f} |w_b|={norms[b]:.4f} |w_a+w_b|={np.linalg.norm(fc2_w[a]+fc2_w[b]):.4f} |w_a-w_b|={np.linalg.norm(fc2_w[a]-fc2_w[b]):.4f}")
    print(f"    top neighbors of {a:2d}: {[(int(x), round(float(cos[a,x]), 3)) for x in top_a]}")
    print(f"    top neighbors of {b:2d}: {[(int(x), round(float(cos[b,x]), 3)) for x in top_b]}")

print("\n--- Mean off-diagonal cosine similarity ---")
off_diag = cos[~np.eye(20, dtype=bool)]
pair_cos = [cos[a,b] for a,b in pairs]
print(f"All off-diag: mean={off_diag.mean():+.4f} std={off_diag.std():.4f} min={off_diag.min():+.4f} max={off_diag.max():+.4f}")
print(f"Target pairs: mean={np.mean(pair_cos):+.4f} std={np.std(pair_cos):.4f} min={np.min(pair_cos):+.4f} max={np.max(pair_cos):+.4f}")

print("\n--- SVD of fc2_w (and centered fc2_w) ---")
s_fc2 = np.linalg.svd(fc2_w, compute_uv=False)
fc2_w_centered = fc2_w - fc2_w.mean(axis=0, keepdims=True)
s_fc2_c = np.linalg.svd(fc2_w_centered, compute_uv=False)
print("fc2_w singular values:", np.round(s_fc2, 4))
print("fc2_w centered singular values:", np.round(s_fc2_c, 4))
print("norm of mean(fc2_w, axis=0):", np.linalg.norm(fc2_w.mean(axis=0)))
print("mean(fc2_b):", fc2_b.mean(), "std(fc2_b):", fc2_b.std())
