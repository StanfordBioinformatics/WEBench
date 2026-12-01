# WHY: Inspect the sparsity pattern of W2 relative to the 8 W1 input-coordinate blocks to see which cross-block covariances enter each v2[j].
import numpy as np
import networkx as nx
from collections import Counter

W1, v1, g1, be1 = W["W1"], W["v1"], W["g1"], W["be1"]
W2, v2, g2, be2 = W["W2"], W["v2"], W["g2"], W["be2"]

# Reconstruct the 8 blocks of W1
nz_W1 = np.abs(W1) > 1e-12
G = nx.Graph()
G.add_nodes_from(range(12))
for r in range(48):
    cols = np.where(nz_W1[r])[0]
    for a in cols:
        for b in cols:
            if a < b:
                G.add_edge(a, b)
blocks = [sorted(list(c)) for c in nx.connected_components(G)]
blocks.sort(key=lambda b: (len(b), b))

# Map each hidden unit i in 0..47 to its block id 0..7
h_to_block = np.zeros(48, dtype=int)
block_to_h = {}
for bi, b in enumerate(blocks):
    rows = [r for r in range(48) if set(np.where(nz_W1[r])[0]).issubset(set(b))]
    block_to_h[bi] = rows
    for r in rows:
        h_to_block[r] = bi

print("Blocks:")
for bi, b in enumerate(blocks):
    print(f"  B{bi}: coords={b} (dim={len(b)}), #h={len(block_to_h[bi])}")

# Check for each row j of W2, which blocks it has nonzero weights on!
nz_W2 = np.abs(W2) > 1e-12
row_block_sets = []
for j in range(96):
    hs = np.where(nz_W2[j])[0]
    bs = tuple(sorted(set(int(h_to_block[i]) for i in hs)))
    row_block_sets.append(bs)

print("\nDistribution of number of blocks touched per row of W2:", Counter(len(bs) for bs in row_block_sets))
counts = Counter(row_block_sets)
print(f"Distinct block subsets touched by rows of W2 ({len(counts)} distinct):")
for bs, cnt in sorted(counts.items(), key=lambda x: (len(x[0]), x[0])):
    dims = [len(blocks[bi]) for bi in bs]
    cross_params = sum(dims[a]*dims[b] for a in range(len(dims)) for b in range(a+1, len(dims)))
    print(f"  blocks={bs} (dims={dims}, cross_params={cross_params}): {cnt} rows of W2")

# Also check if within each block touched by row j, all hidden units of that block are nonzero or only a subset
partial = 0
for j in range(96):
    hs = set(np.where(nz_W2[j])[0])
    for bi in row_block_sets[j]:
        if not set(block_to_h[bi]).issubset(hs):
            partial += 1
print(f"\nNumber of (row, block) pairs with partial hidden-unit support: {partial}")

# Check all pairs of blocks (a, b) with a < b: how many rows of W2 touch BOTH a and b?
print("\nPairwise block coverage by W2 rows (and #rows touching ONLY {a, b}):")
for a in range(len(blocks)):
    for b in range(a+1, len(blocks)):
        n_both = sum(1 for bs in row_block_sets if a in bs and b in bs)
        n_only = sum(1 for bs in row_block_sets if bs == (a, b))
        dim_ab = len(blocks[a]) * len(blocks[b])
        print(f"  (B{a} {blocks[a]}, B{b} {blocks[b]}): dim={dim_ab}, rows_with_both={n_both}, rows_only_ab={n_only}")
