# WHY: Determine the exact support/block structure of W1, solve the 22 within-block entries of Sigma from v1, and inspect W2 structure.
import numpy as np

W1, v1, W2, v2 = W["W1"], W["v1"], W["W2"], W["v2"]

# Find connected components of input coordinates via co-occurrence in rows of W1
adj = np.zeros((12, 12), dtype=bool)
row_supports = []
for i in range(48):
    supp = tuple(np.where(np.abs(W1[i]) > 1e-12)[0].tolist())
    row_supports.append(supp)
    for a in supp:
        for b in supp:
            adj[a, b] = True

# Connected components
visited = set()
blocks = []
for c in range(12):
    if c in visited:
        continue
    comp = []
    stack = [c]
    while stack:
        u = stack.pop()
        if u in visited:
            continue
        visited.add(u)
        comp.append(u)
        for v in range(12):
            if adj[u, v] and v not in visited:
                stack.append(v)
    blocks.append(sorted(comp))

print("Input coordinate blocks:", blocks)
for bi, blk in enumerate(blocks):
    rows_in_blk = [i for i in range(48) if set(row_supports[i]).issubset(set(blk))]
    print(f"  Block {bi}: cols={blk} (size {len(blk)}, sym params={len(blk)*(len(blk)+1)//2}), num W1 rows={len(rows_in_blk)}")

# Check if every row lies strictly inside one block
all_inside = all(any(set(s).issubset(set(blk)) for blk in blocks) for s in row_supports)
print("Every W1 row lies in a single block:", all_inside)

# Solve for each diagonal block of Sigma from v1!
Sigma_diag_blocks = np.zeros((12, 12))
for bi, blk in enumerate(blocks):
    rows_in_blk = [i for i in range(48) if set(row_supports[i]).issubset(set(blk))]
    k = len(blk)
    iu = np.triu_indices(k)
    A_blk = np.zeros((len(rows_in_blk), len(iu[0])))
    y_blk = v1[rows_in_blk]
    for r_idx, row in enumerate(rows_in_blk):
        w = W1[row, blk]
        M = np.outer(w, w)
        vec = M[iu].copy()
        vec[iu[0] != iu[1]] *= 2.0
        A_blk[r_idx] = vec
    sol, _, rk, sv = np.linalg.lstsq(A_blk, y_blk, rcond=None)
    res = A_blk @ sol - y_blk
    S_blk = np.zeros((k, k))
    S_blk[iu] = sol
    S_blk = S_blk + S_blk.T - np.diag(np.diag(S_blk))
    eigvals = np.linalg.eigvalsh(S_blk)
    print(f"\nBlock {bi} {blk}: A_blk shape={A_blk.shape}, rank={rk}, max_res={np.max(np.abs(res)):.3e}")
    print(f"  S_blk =\n{np.round(S_blk, 6)}")
    print(f"  eigvals = {np.round(eigvals, 6)}")
    for a_i, a in enumerate(blk):
        for b_i, b in enumerate(blk):
            Sigma_diag_blocks[a, b] = S_blk[a_i, b_i]

# Check W2 sparsity or block structure
print("\nW2 exact zeros:", np.sum(np.abs(W2) < 1e-12), "out of", W2.size)
# Check how much of v2 is already explained by Sigma_diag_blocks alone (setting cross-block covariances to 0)!
