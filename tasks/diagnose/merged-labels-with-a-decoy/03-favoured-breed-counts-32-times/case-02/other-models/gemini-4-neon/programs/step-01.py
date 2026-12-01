# WHY: Inspect shapes and weight-only summary statistics of the head (fc2_b, fc2_w, fc1_b, fc1_w) grouped by the three breed groups A, B, C.
import numpy as np

print("Keys in W:", sorted(W.keys()))
for k in sorted(W.keys()):
    arr = W[k]
    print(f"  {k:10s}: shape={str(arr.shape):16s} dtype={arr.dtype} mean={arr.mean():+.5f} std={arr.std():.5f} min={arr.min():+.5f} max={arr.max():+.5f}")

breeds = [
    "0: American Bulldog",
    "1: American Pit Bull Terrier",
    "2: Bombay",
    "3: Boxer",
    "4: British Shorthair",
    "5: Great Pyrenees",
    "6: Havanese",
    "7: Russian Blue",
    "8: Samoyed",
    "9: Sphynx",
    "10: Staffordshire Bull Terrier",
    "11: Wheaten Terrier",
]

groups = {
    "A": [0, 1, 3, 10],
    "B": [2, 4, 7, 9],
    "C": [5, 6, 8, 11],
}

fc2_w = W["fc2_w"]  # (12, 128)
fc2_b = W["fc2_b"]  # (12,)
fc1_w = W["fc1_w"]  # (128, 128)
fc1_b = W["fc1_b"]  # (128,)

print("\n=== FC2 PER-CLASS STATISTICS ===")
header = f"{'Grp':3s} {'ID':>2s} {'Breed':30s} {'fc2_b':>9s} {'L2':>8s} {'mean':>9s} {'med':>9s} {'std':>8s} {'min':>9s} {'max':>9s} {'pos%':>6s} {'sum+':>8s} {'sum-':>8s}"
print(header)
for gname, idxs in groups.items():
    for i in idxs:
        row = fc2_w[i]
        print(
            f"{gname:3s} {i:2d} {breeds[i]:30s} "
            f"{fc2_b[i]:+9.5f} {np.linalg.norm(row):8.5f} "
            f"{row.mean():+9.5f} {np.median(row):+9.5f} {row.std():8.5f} "
            f"{row.min():+9.5f} {row.max():+9.5f} {100*(row>0).mean():6.1f} "
            f"{row[row>0].sum():+8.4f} {row[row<0].sum():+8.4f}"
        )
    print("-" * len(header))

print("\n=== FC2_W PAIRWISE COSINE SIMILARITY (ordered by group A, B, C) ===")
order = groups["A"] + groups["B"] + groups["C"]
norms = np.linalg.norm(fc2_w, axis=1, keepdims=True)
cos = (fc2_w @ fc2_w.T) / (norms @ norms.T)
print("     " + " ".join(f"{i:6d}" for i in order))
for i in order:
    print(f"{i:3d}: " + " ".join(f"{cos[i, j]:+6.3f}" for j in order))

print("\n=== FC2_W PAIRWISE DOT PRODUCTS (ordered by group A, B, C) ===")
dots = fc2_w @ fc2_w.T
print("     " + " ".join(f"{i:6d}" for i in order))
for i in order:
    print(f"{i:3d}: " + " ".join(f"{dots[i, j]:+6.3f}" for j in order))
