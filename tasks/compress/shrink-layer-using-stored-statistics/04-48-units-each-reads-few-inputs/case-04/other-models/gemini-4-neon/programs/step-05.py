# WHY: Inspect which of the 6 hidden blocks each row of W2 connects, to understand how v2 constrains the 57 off-diagonal entries of Sigma.
import numpy as np
from collections import Counter

W1 = W["W1"]
W2 = W["W2"]
v2 = W["v2"]

# Reconstruct exact block partition
nz1 = np.abs(W1) > 1e-12
col_groups = []
seen_cols = set()
for c in range(12):
    if c in seen_cols:
        continue
    rows = set(np.where(nz1[:, c])[0])
    cols = {c}
    while True:
        nc = set(np.where(nz1[list(rows), :].any(axis=0))[0])
        nr = set(np.where(nz1[:, list(cols | nc)].any(axis=1))[0])
        if nc <= cols and nr <= rows:
            break
        cols |= nc
        rows |= nr
    seen_cols |= cols
    col_groups.append((sorted(cols), sorted(rows)))

for b, (cols, rows) in enumerate(col_groups):
    print(f"Block {b}: input_cols={cols} (dim={len(cols)}), n_hidden={len(rows)}")

# For each row j of W2, find which blocks have nonzero weights
row_blocks = []
for j in range(96):
    touched = tuple(b for b, (_, rows) in enumerate(col_groups) if np.any(np.abs(W2[j, rows]) > 1e-12))
    row_blocks.append(touched)

cnt = Counter(row_blocks)
print("\nDistribution of block-subsets touched by the 96 rows of W2:")
for subset, c in sorted(cnt.items(), key=lambda kv: (len(kv[0]), kv[0])):
    print(f"  blocks {subset}: {c} rows")

# Check for each unordered pair (a, b) with a < b: how many rows touch BOTH a and b, and how many touch ONLY {a, b}
print("\nPairwise block coverage in W2:")
total_unknowns = 0
for a in range(6):
    for b in range(a + 1, 6):
        da, db = len(col_groups[a][0]), len(col_groups[b][0])
        n_unk = da * db
        total_unknowns += n_unk
        n_both = sum(1 for rb in row_blocks if a in rb and b in rb)
        n_only = sum(1 for rb in row_blocks if rb == (a, b))
        print(f"  pair ({a},{b}) [unk={n_unk:2d}]: rows touching both = {n_both:2d}, rows touching ONLY ({a},{b}) = {n_only:2d}")
print(f"Total off-diagonal block unknowns: {total_unknowns}")
