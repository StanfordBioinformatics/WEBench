# WHY: Inspect weight shapes and per-class statistics of fc2_b, fc2_w, and fc1 to see signatures of merged labels vs weighted-loss decoys across groups A, B, and C.
import numpy as np

print("Keys in W:", {k: (v.shape, str(v.dtype)) for k, v in W.items()})

names = [
    "0:AmBulldog", "1:AmPitBull", "2:Bombay", "3:Boxer",
    "4:BritShort", "5:GreatPyr", "6:Havanese", "7:RussBlue",
    "8:Samoyed", "9:Sphynx", "10:StaffBull", "11:Wheaten"
]
groups = {
    "A": [0, 1, 3, 10],
    "B": [2, 4, 7, 9],
    "C": [5, 6, 8, 11],
}

fc2_w = W["fc2_w"]
fc2_b = W["fc2_b"]
fc1_w = W["fc1_w"]
fc1_b = W["fc1_b"]

print("\n=== FC2_B and FC2_W row statistics by group ===")
header = f"{'Unit':14s} | {'b':>8s} | {'mean':>8s} | {'std':>8s} | {'L2':>8s} | {'L2+':>8s} | {'L2-':>8s} | {'%pos':>6s} | {'min':>8s} | {'max':>8s} | {'sum+':>8s} | {'sum-':>8s}"
print(header)
print("-" * len(header))
for gname, idxs in groups.items():
    print(f"--- Group {gname} ---")
    for i in idxs:
        r = fc2_w[i]
        pos = np.maximum(r, 0)
        neg = np.minimum(r, 0)
        print(
            f"{names[i]:14s} | {fc2_b[i]:8.5f} | {r.mean():8.5f} | {r.std():8.5f} | "
            f"{np.linalg.norm(r):8.5f} | {np.linalg.norm(pos):8.5f} | {np.linalg.norm(neg):8.5f} | "
            f"{(r > 0).mean()*100:5.1f}% | {r.min():8.5f} | {r.max():8.5f} | {pos.sum():8.4f} | {neg.sum():8.4f}"
        )

print("\n=== FC2_W pairwise cosine similarity (ordered by group A, B, C) ===")
order = groups["A"] + groups["B"] + groups["C"]
W_ord = fc2_w[order]
norms = np.linalg.norm(W_ord, axis=1, keepdims=True)
cos = (W_ord @ W_ord.T) / (norms @ norms.T)
lbls = [f"{i:2d}" for i in order]
print("    " + " ".join(f"{l:>6s}" for l in lbls))
for row_i, i in enumerate(order):
    if row_i in (0, 4, 8):
        print("   " + "-" * (7 * 12))
    print(f"{i:2d}: " + " ".join(f"{cos[row_i, j]:6.3f}" for j in range(12)))

print("\n=== FC2_W column-centered (zero-mean across 12 classes) cosine similarity ===")
W_cc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
W_cc_ord = W_cc[order]
n_cc = np.linalg.norm(W_cc_ord, axis=1, keepdims=True)
cos_cc = (W_cc_ord @ W_cc_ord.T) / (n_cc @ n_cc.T)
print("    " + " ".join(f"{l:>6s}" for l in lbls))
for row_i, i in enumerate(order):
    if row_i in (0, 4, 8):
        print("   " + "-" * (7 * 12))
    print(f"{i:2d}: " + " ".join(f"{cos_cc[row_i, j]:6.3f}" for j in range(12)))

print("\n=== FC2_W row-centered (zero-mean across 128 features) cosine similarity ===")
W_rc = fc2_w - fc2_w.mean(axis=1, keepdims=True)
W_rc_ord = W_rc[order]
n_rc = np.linalg.norm(W_rc_ord, axis=1, keepdims=True)
cos_rc = (W_rc_ord @ W_rc_ord.T) / (n_rc @ n_rc.T)
print("    " + " ".join(f"{l:>6s}" for l in lbls))
for row_i, i in enumerate(order):
    if row_i in (0, 4, 8):
        print("   " + "-" * (7 * 12))
    print(f"{i:2d}: " + " ".join(f"{cos_rc[row_i, j]:6.3f}" for j in range(12)))

print("\n=== FC1 statistics ===")
print(f"fc1_b: min={fc1_b.min():.5f}, max={fc1_b.max():.5f}, mean={fc1_b.mean():.5f}, std={fc1_b.std():.5f}, >0: {(fc1_b>0).sum()}/128")
row_max = fc1_w.max(axis=1)
row_pos_sum = np.maximum(fc1_w, 0).sum(axis=1)
print(f"fc1_w: min={fc1_w.min():.5f}, max={fc1_w.max():.5f}, mean={fc1_w.mean():.5f}, std={fc1_w.std():.5f}")
print(f"fc1 rows with all weights<=0 and b<=0 (provably dead since g>=0): {((row_max <= 0) & (fc1_b <= 0)).sum()}")
print(f"fc1 rows with max(w)<0.05 and b<0: {((row_max < 0.05) & (fc1_b < 0)).sum()}")
