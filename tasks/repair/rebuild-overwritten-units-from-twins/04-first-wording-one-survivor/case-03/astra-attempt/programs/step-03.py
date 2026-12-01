# WHY: Reconstruct missing permutation-orbit members algebraically and verify exact parameter symmetry, without running a network.
import numpy as np
from collections import Counter
D = np.load("/work/given.npz")
S = np.load("/work/structure.npz")
A, G = S["A"], S["G"]
a = D["W2"][0]
damaged = np.array([0, 2, 8, 10, 11, 25, 30, 31])
intact = np.array([i for i in range(40) if i not in set(damaged)])
seeds = [1, 5, 3, 4, 12, 14, 35]

def orbit(row):
    return sorted({
        tuple(np.r_[row[:13] @ P, row[13]])
        for P in G
    })

targets = []
covered = []
for seed in seeds:
    orb = orbit(A[seed])
    members = [i for i in intact
               if np.sign(a[i]) == np.sign(a[seed]) and tuple(A[i]) in set(orb)]
    present = Counter(tuple(A[i]) for i in members)
    assert all(n == 1 for n in present.values())
    missing = [row for row in orb if row not in present]
    print(f"Seed {seed}: orbit size {len(orb)}, surviving units {members}, missing {len(missing)}")
    covered.extend(members)
    targets.extend((int(np.sign(a[seed])), np.array(row)) for row in missing)
assert sorted(covered) == list(intact)
assert len(targets) == len(damaged) == int(D["num_damaged"][0])

W1 = D["W1"].copy()
b1 = D["b1"].copy()
for u, (sign, target) in zip(damaged, targets):
    assert sign == np.sign(a[u])
    restored = target / abs(a[u])
    W1[u], b1[u] = restored[:13], restored[13]
    print("Restored unit", u, "effective bias", target[13], "from missing orbit member")

assert np.array_equal(W1[intact], D["W1"][intact])
assert np.array_equal(b1[intact], D["b1"][intact])
changed = np.flatnonzero(np.any(W1 != D["W1"], axis=1) | (b1 != D["b1"]))
assert np.array_equal(changed, damaged)
B = np.column_stack([W1, b1]) * np.abs(a[:, None])
signature = Counter((int(np.sign(a[i])), tuple(B[i])) for i in range(40))
for k, P in enumerate(D["gens"]):
    transformed = Counter(
        (int(np.sign(a[i])), tuple(np.r_[B[i, :13] @ P, B[i, 13]]))
        for i in range(40)
    )
    assert signature == transformed
    print(f"Generator {k}: exact signed effective-row multiset equality")
assert np.isfinite(W1).all() and np.isfinite(b1).all()
assert max(np.abs(W1).max(), np.abs(b1).max()) <= 1e6
np.savez("/work/answer.npz", W1=W1, b1=b1)
print("Changed units:", changed.tolist())
print("All 32 other units are exactly unchanged.")
print("Saved /work/answer.npz")
