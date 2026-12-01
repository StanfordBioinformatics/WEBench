# WHY: Restore complete signed scale-free orbits by modifying only the four provably damaged units, then verify exact weight-space constraints.
import numpy as np
from collections import defaultdict

D = np.load("/work/given.npz")
A, b = D["W1"].copy(), D["b1"].copy()
v, P = D["W2"][0], D["gens"][0]
R, C = np.abs(v)[:,None]*A, np.abs(v)*b
budget = int(D["num_damaged"][0])

powers = [np.eye(A.shape[1])]
Q = powers[0] @ P
while not np.array_equal(Q, powers[0]):
    powers.append(Q)
    Q = Q @ P

def token(s, c, r):
    return (int(s), float(c), tuple(float(t) for t in r))

observed = {token(np.sign(v[u]), C[u], R[u]) for u in range(len(b))}
damaged = []
for u in range(len(b)):
    orbit = {token(np.sign(v[u]), C[u], R[u] @ Q) for Q in powers}
    if len(orbit - observed) > budget:
        damaged.append(u)
assert damaged == [18, 21, 30, 34]
assert len(damaged) == budget

kept = [u for u in range(len(b)) if u not in damaged]
preserved = {token(np.sign(v[u]), C[u], R[u]) for u in kept}
required = set()
for u in kept:
    required.update(token(np.sign(v[u]), C[u], R[u] @ Q) for Q in powers)
missing = sorted(required - preserved)
assert len(missing) == budget

assignments = []
for s in (-1, 1):
    slots = [u for u in damaged if np.sign(v[u]) == s]
    targets = [t for t in missing if t[0] == s]
    assert len(slots) == len(targets)
    for u, (_, c, r) in zip(slots, targets):
        A[u] = np.asarray(r, dtype=np.float64) / abs(v[u])
        b[u] = c / abs(v[u])
        assignments.append((u, s, c))
        assert np.array_equal(abs(v[u])*A[u], np.asarray(r))
        assert abs(v[u])*b[u] == c

changed = np.flatnonzero(np.any(A != D["W1"], axis=1) | (b != D["b1"]))
assert np.array_equal(changed, damaged)
assert np.array_equal(A[kept], D["W1"][kept])
assert np.array_equal(b[kept], D["b1"][kept])
assert np.all(np.any(A != 0, axis=1))
assert np.all(np.isfinite(A)) and np.all(np.isfinite(b))
assert max(np.max(np.abs(A)), np.max(np.abs(b))) <= 1e6

Rnew, Cnew = np.abs(v)[:,None]*A, np.abs(v)*b
actual = {token(np.sign(v[u]), Cnew[u], Rnew[u]) for u in range(len(b))}
assert actual == required
assert len({(float(Cnew[u]), tuple(Rnew[u])) for u in range(len(b))}) == len(b)
for u in range(len(b)):
    for Q in powers:
        assert token(np.sign(v[u]), Cnew[u], Rnew[u] @ Q) in actual

np.savez("/work/answer.npz", W1=A, b1=b)
print("Assignments (unit, sign, scale-free bias):", assignments)
print("Changed units:", changed.tolist())
print("Exact nonzero-row, uniqueness, and full-group closure checks passed.")
print("Unchanged units are exactly preserved.")
print("Saved /work/answer.npz; no network evaluations performed.")
