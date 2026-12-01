# WHY: Inspect shapes and summary statistics of all weights in W, especially per-class statistics of fc2_b, fc2_w, and fc1.
import numpy as np

print("Keys in W:", list(W.keys()))
for k, v in W.items():
    print(f"  {k:10s} shape={str(v.shape):16s} dtype={v.dtype} min={v.min():+.5f} max={v.max():+.5f} mean={v.mean():+.5f} std={v.std():.5f}")

breeds = [
    "0: American Bulldog",
    "1: American Pit Bull Terrier",
    "2: Basset Hound",
    "3: Beagle",
    "4: Bombay",
    "5: Boxer",
    "6: British Shorthair",
    "7: English Setter",
    "8: German Shorthaired Pointer",
    "9: Russian Blue",
    "10: Sphynx",
    "11: Staffordshire Bull Terrier",
]
groups = {
    "A": [0, 1, 5, 11],
    "B": [2, 3, 7, 8],
    "C": [4, 6, 9, 10],
}

fc2_w = W["fc2_w"]
fc2_b = W["fc2_b"]
fc1_w = W["fc1_w"]
fc1_b = W["fc1_b"]

print("\n=== Per-breed fc2 stats grouped by A, B, C ===")
for gname, idxs in groups.items():
    print(f"\nGroup {gname} {idxs}:")
    print(f"{'Breed':32s} {'fc2_b':>9s} {'w_mean':>9s} {'w_std':>9s} {'w_norm':>9s} {'w_min':>9s} {'w_max':>9s} {'frac>0':>7s}")
    for i in idxs:
        w = fc2_w[i]
        print(f"{breeds[i]:32s} {fc2_b[i]:+9.5f} {w.mean():+9.5f} {w.std():9.5f} {np.linalg.norm(w):9.5f} {w.min():+9.5f} {w.max():+9.5f} {(w > 0).mean():7.3f}")

print("\n=== fc2_w cosine similarity matrix (ordered by groups A, B, C) ===")
order = groups["A"] + groups["B"] + groups["C"]
W_normed = fc2_w / np.linalg.norm(fc2_w, axis=1, keepdims=True)
cos = W_normed @ W_normed.T
header = "     " + " ".join(f"{i:6d}" for i in order)
print(header)
for i in order:
    row = " ".join(f"{cos[i, j]:+6.3f}" for j in order)
    print(f"{i:3d}: {row}")

print("\n=== fc2_w centered (subtract col mean) cosine similarity ===")
fc2_wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
Wc_normed = fc2_wc / np.linalg.norm(fc2_wc, axis=1, keepdims=True)
cos_c = Wc_normed @ Wc_normed.T
print(header)
for i in order:
    row = " ".join(f"{cos_c[i, j]:+6.3f}" for j in order)
    print(f"{i:3d}: {row}")
