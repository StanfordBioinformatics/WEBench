# WHY: Inspect per-breed correlations with fc1_row_mean, per-hidden-unit class selectivity, and within-group weight relationships.
import numpy as np

fc2_w = W["fc2_w"]   # (12, 128)
fc2_b = W["fc2_b"]   # (12,)
fc1_w = W["fc1_w"]   # (128, 128)
fc1_b = W["fc1_b"]   # (128,)

groups = {"A": [0, 1, 5, 11], "B": [2, 3, 7, 8], "C": [4, 6, 9, 10]}
order = groups["A"] + groups["B"] + groups["C"]

fc1_row_mean = fc1_w.mean(axis=1)
fc1_row_norm = np.linalg.norm(fc1_w, axis=1)
fc2_col_mean = fc2_w.mean(axis=0)

print("=== Correlation of each breed's fc2_w[c, :] with fc1_row_mean, fc1_b, fc1_row_norm, fc2_col_mean ===")
print(f"{'cls':>4s} {'grp':>3s} {'corr(fc1_m)':>11s} {'corr(fc1_b)':>11s} {'corr(fc1_n)':>11s} {'corr(fc2_cm)':>12s} {'w_mean':>9s} {'fc2_b':>9s}")
for gname, idxs in groups.items():
    for c in idxs:
        r_m = np.corrcoef(fc2_w[c], fc1_row_mean)[0, 1]
        r_b = np.corrcoef(fc2_w[c], fc1_b)[0, 1]
        r_n = np.corrcoef(fc2_w[c], fc1_row_norm)[0, 1]
        r_cm = np.corrcoef(fc2_w[c], fc2_col_mean)[0, 1]
        print(f"{c:4d} {gname:>3s} {r_m:+11.4f} {r_b:+11.4f} {r_n:+11.4f} {r_cm:+12.4f} {fc2_w[c].mean():+9.5f} {fc2_b[c]:+9.5f}")

# Classify each hidden unit u by its argmax class in fc2_w (or top group)
# Wait: because some classes had their entire row shifted up/down, let's ALSO check argmax of ROW-CENTERED fc2_w (subtract row mean from each class)!
fc2_rc = fc2_w - fc2_w.mean(axis=1, keepdims=True)
fc2_rz = fc2_rc / fc2_rc.std(axis=1, keepdims=True)

print("\n=== Argmax counts: raw vs row-centered vs row-zscored ===")
arg_raw = np.argmax(fc2_w, axis=0)
arg_rc = np.argmax(fc2_rc, axis=0)
arg_rz = np.argmax(fc2_rz, axis=0)
min_raw = np.argmin(fc2_w, axis=0)
min_rc = np.argmin(fc2_rc, axis=0)
print(f"{'cls':>4s} {'grp':>3s} {'max_raw':>7s} {'max_rc':>7s} {'max_rz':>7s} {'min_raw':>7s} {'min_rc':>7s}")
for gname, idxs in groups.items():
    for c in idxs:
        print(f"{c:4d} {gname:>3s} {(arg_raw==c).sum():7d} {(arg_rc==c).sum():7d} {(arg_rz==c).sum():7d} {(min_raw==c).sum():7d} {(min_rc==c).sum():7d}")

# For each breed c, take the hidden units where arg_rz == c (units most specific to c relative to c's own distribution)
# and print the mean fc2_w[j, I_c] for all 12 classes j, PLUS mean fc1_row_mean on I_c!
print("\n=== Mean fc2_w[j, I_c] where I_c = {u : argmax_k fc2_rz[k, u] == c} ===")
print("Rows = neuron owner c (by row-zscored argmax); Cols = output class j (ordered A, B, C)")
header = "  c (cnt, fc1_m) | " + " ".join(f"{j:6d}" for j in order)
print(header)
print("-" * len(header))
for c in order:
    mask = (arg_rz == c)
    if mask.sum() == 0:
        continue
    vals = " ".join(f"{fc2_w[j, mask].mean():+6.3f}" for j in order)
    print(f"{c:3d} ({mask.sum():2d}, {fc1_row_mean[mask].mean():+.3f}) | {vals}")

print("\n=== Same table using ROW-CENTERED fc2_rc[j, I_c] ===")
print(header)
print("-" * len(header))
for c in order:
    mask = (arg_rz == c)
    if mask.sum() == 0:
        continue
    vals = " ".join(f"{fc2_rc[j, mask].mean():+6.3f}" for j in order)
    print(f"{c:3d} ({mask.sum():2d}, {fc1_row_mean[mask].mean():+.3f}) | {vals}")
