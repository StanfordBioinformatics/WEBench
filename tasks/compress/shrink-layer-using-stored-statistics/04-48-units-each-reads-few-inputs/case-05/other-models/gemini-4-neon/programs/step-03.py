# WHY: Determine the exact block/sparsity structure of W1 and W2, and solve the exact linear equations from v1 for the within-block entries of Sigma.
import numpy as np
import networkx as nx

W1, v1, g1, be1 = W["W1"], W["v1"], W["g1"], W["be1"]
W2, v2, g2, be2 = W["W2"], W["v2"], W["g2"], W["be2"]

# Check exact sparsity of W1
nz_W1 = np.abs(W1) > 1e-12
print("W1 nonzero count:", np.sum(nz_W1), "out of", W1.size)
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
print("Input coordinate blocks in W1:", blocks)
for b in blocks:
    rows = [r for r in range(48) if set(np.where(nz_W1[r])[0]).issubset(set(b)) and len(np.where(nz_W1[r])[0]) > 0]
    print(f"  Block {b} (dim {len(b)}, sym_dim {len(b)*(len(b)+1)//2}): {len(rows)} hidden rows -> {rows}")

# Solve each block's Sigma_bb from v1!
Sigma_diag_blocks = np.zeros((12, 12))
for b in blocks:
    rows = [r for r in range(48) if set(np.where(nz_W1[r])[0]).issubset(set(b))]
    k = len(b)
    ii, jj = np.triu_indices(k)
    A_b = np.zeros((len(rows), len(ii)))
    for ri, r in enumerate(rows):
        w = W1[r, b]
        for idx, (i, j) in enumerate(zip(ii, jj)):
            A_b[ri, idx] = w[i] * w[j] * (1.0 if i == j else 2.0)
    y_b = v1[rows]
    sol, _, rnk, sv = np.linalg.lstsq(A_b, y_b, rcond=None)
    res = np.linalg.norm(A_b @ sol - y_b) / np.linalg.norm(y_b)
    S_b = np.zeros((k, k))
    for idx, (i, j) in enumerate(zip(ii, jj)):
        S_b[i, j] = S_b[j, i] = sol[idx]
    eigs = np.linalg.eigvalsh(S_b)
    print(f"\nBlock {b}: rank={rnk}/{len(ii)}, rel_res={res:.3e}, eigs={eigs}")
    print(S_b)
    for pi, ci in enumerate(b):
        for pj, cj in enumerate(b):
            Sigma_diag_blocks[ci, cj] = S_b[pi, pj]

# Also check W2 sparsity/structure
nz_W2 = np.abs(W2) > 1e-12
print("\nW2 nonzero count:", np.sum(nz_W2), "out of", W2.size)
print("W2 min abs:", np.min(np.abs(W2)), "max abs:", np.max(np.abs(W2)))
