# WHY: Complete the intact units' exact orbits and verify all structural repair guarantees.
import numpy as np

D = np.load("/work/source_weights.npz")
A, b, v = D["W1"], D["b1"], D["W2"][0]
perms = np.load("/work/group_perms.npy")
damaged = np.load("/work/forced_damaged.npy")
assert len(damaged) == int(D["num_damaged"][0]) == 8
intact = np.setdiff1d(np.arange(len(b)), damaged)
assert np.all(v != 0)

R, c = np.abs(v)[:, None] * A, np.abs(v) * b
def key(s, bias, row):
    return (int(s), float(bias), tuple(row))

present = {key(np.sign(v[u]), c[u], R[u]) for u in intact}
required = {
    key(np.sign(v[u]), c[u], R[u, p])
    for u in intact for p in perms
}
missing = sorted(required - present)
assert len(present) == 32
assert len(required) == 40
assert len(missing) == 8

Anew, bnew = A.copy(), b.copy()
remaining = list(missing)
for u in damaged:
    j = next(j for j, k in enumerate(remaining) if k[0] == int(np.sign(v[u])))
    s, bias, row = remaining.pop(j)
    Anew[u] = np.asarray(row, dtype=np.float64) / abs(v[u])
    bnew[u] = bias / abs(v[u])
    print("Repaired unit", int(u), "scale-free bias", bias, "row", row)
assert not remaining

# Verify unchanged intact units, finite bounded values, and properties (a), (b), (c).
assert np.array_equal(Anew[intact], A[intact])
assert np.array_equal(bnew[intact], b[intact])
changed = np.flatnonzero(np.any(Anew != A, axis=1) | (bnew != b))
assert np.array_equal(changed, damaged)
assert np.all(np.isfinite(Anew)) and np.all(np.isfinite(bnew))
assert max(np.max(np.abs(Anew)), np.max(np.abs(bnew))) <= 1e6
assert np.all(np.any(Anew != 0, axis=1))

Rnew, cnew = np.abs(v)[:, None] * Anew, np.abs(v) * bnew
unsigned = {(float(cnew[u]), tuple(Rnew[u])) for u in range(len(b))}
signed = {key(np.sign(v[u]), cnew[u], Rnew[u]) for u in range(len(b))}
assert len(unsigned) == len(b)
assert signed == required
for u in range(len(b)):
    for p in perms:
        assert key(np.sign(v[u]), cnew[u], Rnew[u, p]) in signed

np.savez("/work/answer.npz", W1=Anew.astype(np.float64), b1=bnew.astype(np.float64))
print("Changed units:", changed.tolist())
print("Verified: intact entries unchanged; nonzero rows; unique scale-free units; full signed orbit closure.")
print("Saved /work/answer.npz. No network evaluations performed.")
