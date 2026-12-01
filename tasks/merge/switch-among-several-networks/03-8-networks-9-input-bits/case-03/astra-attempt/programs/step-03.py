# WHY: Construct the merged network by analytic routing and a weight-only bias decomposition.
import os
import numpy as np

os.makedirs("/work", exist_ok=True)
sel_raw = np.asarray(W["selector_bits"])
sel = sel_raw.astype(int)
assert np.array_equal(sel_raw, sel)
assert len(set(sel.tolist())) == 3

d, B, N = 9, 3, 8
A = np.zeros((d, 36), dtype=np.float64)
b = np.zeros(36, dtype=np.float64)
O = np.zeros((36, 1), dtype=np.float64)
skip = np.zeros((d, 1), dtype=np.float64)
bias_table = np.array([W[f"net{i}_bo"][0] for i in range(N)], dtype=np.float64)
margins = []
quarter_grid = True

for c in range(N):
    Ac = np.array(W[f"net{c}_W1"], dtype=np.float64, copy=True)
    bc = np.array(W[f"net{c}_b1"], dtype=np.float64, copy=True)
    Oc = np.array(W[f"net{c}_Wo"], dtype=np.float64, copy=True)
    bits = ((c >> np.arange(B)) & 1)
    upper = bc + np.maximum(Ac, 0).sum(axis=0)
    M = np.ceil(np.maximum(upper, 0)) + 1
    block = slice(4*c, 4*c+4)
    A[:, block] = Ac
    A[sel, block] += (2*bits-1)[:, None] * M[None, :]
    b[block] = bc - bits.sum()*M
    O[block] = Oc
    margins.extend((M-upper).tolist())

    # Algebraic coefficient checks: these do not evaluate any network.
    assert np.array_equal(
        A[sel, block] - (2*bits-1)[:, None]*M[None, :], Ac[sel, :]
    )
    assert np.array_equal(b[block] + bits.sum()*M, bc)
    for arr in (Ac, bc, Oc, np.asarray(W[f"net{c}_bo"])):
        quarter_grid &= bool(np.all(arr*4 == np.rint(arr*4)))

# Boolean Möbius transform of source output-bias weights.
coeff = bias_table.copy()
for t in range(B):
    for mask in range(N):
        if mask & (1 << t):
            coeff[mask] -= coeff[mask ^ (1 << t)]

# Invert the transform to verify the weight-table decomposition.
recovered = coeff.copy()
for t in range(B):
    for mask in range(N):
        if mask & (1 << t):
            recovered[mask] += recovered[mask ^ (1 << t)]
assert np.array_equal(recovered, bias_table)

bo = np.array([coeff[0]], dtype=np.float64)
for t in range(B):
    skip[sel[t], 0] = coeff[1 << t]

j = 32
for mask in range(N):
    members = [t for t in range(B) if mask & (1 << t)]
    if len(members) >= 2:
        # On Boolean inputs, ReLU(sum(selected bits) - |members| + 1)
        # is their product.
        A[sel[members], j] = 1
        b[j] = 1-len(members)
        O[j, 0] = coeff[mask]
        j += 1
assert j == 36

np.savez("/work/answer.npz", W1=A, b1=b, Wo=O, bo=bo, skip=skip)

# Prepare eight inputs per selector code for EXECUTE, without evaluating networks.
free = [i for i in range(d) if i not in set(sel.tolist())]
patterns = np.array([0, 63, 21, 42, 1, 2, 4, 8])
for c in range(N):
    X = np.zeros((8, d), dtype=np.float64)
    X[:, sel] = ((c >> np.arange(B)) & 1)
    X[:, free] = ((patterns[:, None] >> np.arange(len(free))) & 1)
    np.save(f"/work/probe{c}.npy", X)

print("Saved /work/answer.npz")
print("Minimum nonmatching suppression margin:", min(margins))
print("Bias Möbius coefficients:", coeff)
print("Bias-table reconstruction exact:", np.array_equal(recovered, bias_table))
print("All source parameters are quarter-grid values:", quarter_grid)
print("Maximum absolute target parameter:", max(np.abs(v).max() for v in (A, b, O, bo, skip)))
