# WHY: Restore the five missing permutation-orbit contributions and verify the repair using weights only.
import numpy as np
import sympy as sp
from collections import Counter

d = np.load("/work/given.npz")
w, b, v = d["W1"], d["b1"], d["W2"][0]
group = np.load("/work/group.npy")
a = np.c_[np.abs(v[:, None])*w, np.abs(v)*b]

def orbit(z):
    return sorted(set(tuple(np.r_[z[:-1]@q, z[-1]]) for q in group))

# Each anchor belongs to a surviving orbit with exactly one missing member.
# The assigned damaged unit has the same outgoing sign as that orbit.
assignments = [(0, 2), (3, 30), (5, 24), (6, 34), (10, 37)]
damaged = [2, 24, 30, 34, 37]
new_w, new_b = w.copy(), b.copy()
missing_forms = []
audit = []
for anchor, target in assignments:
    forms = orbit(a[anchor])
    members = [u for u in range(len(b)) if tuple(a[u]) in forms]
    missing = [z for z in forms if z not in {tuple(a[u]) for u in members}]
    assert len(missing) == 1
    assert len(members) == len(forms)-1
    assert all(np.sign(v[u]) == np.sign(v[target]) for u in members)
    z = np.array(missing[0], dtype=np.float64)
    new_w[target] = z[:-1]/abs(v[target])
    new_b[target] = z[-1]/abs(v[target])
    missing_forms.append(z)
    audit.append((anchor, target, members, len(forms)))
    print("target", target, "orbit anchored at", anchor, "survivors", members)
    print("restored W1:", new_w[target], "b1:", new_b[target])

# Exact normalized-affine multiset closure proves parameter-level invariance
# after using positive homogeneity to absorb each |W2| into its affine form.
new_a = np.c_[np.abs(v[:, None])*new_w, np.abs(v)*new_b]
def signed_multiset(a):
    return Counter((int(np.sign(v[u])), tuple(z)) for u, z in enumerate(a))
expected = signed_multiset(new_a)
for q in group:
    transformed = np.c_[new_a[:, :-1]@q, new_a[:, -1]]
    assert signed_multiset(transformed) == expected

changed = np.flatnonzero(np.any(new_w != w, axis=1) | (new_b != b))
assert changed.tolist() == damaged
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.max(abs(new_w)), np.max(abs(new_b))) <= 1e6

# Reversing a missing affine form preserves its kink but introduces a linear
# difference. Full row rank of these non-invariant linear components rules
# out any nonempty collection of reversals in an invariant original.
missing_forms = np.array(missing_forms)
projector = np.eye(18) - np.mean(group, axis=0)
noninvariant = missing_forms[:, :-1] @ projector
exact = sp.Matrix([[sp.Rational(float(x)) for x in row] for row in noninvariant])
rank = exact.rank()
assert rank == 5
pivot_columns = exact.rref()[1]
minor_det = exact[:, list(pivot_columns)].det()
print("Changed units:", changed.tolist())
print("Exact signed-orbit closure: verified for all", len(group), "group elements")
print("Exact non-invariant-component rank:", rank)
print("Witness columns:", pivot_columns, "determinant:", minor_det)
print("All other units: unchanged")
print("Maximum magnitude:", max(np.max(abs(new_w)), np.max(abs(new_b))))
np.savez("/work/answer.npz", W1=new_w, b1=new_b)
np.savez("/work/repair_certificate.npz",
         damaged=np.array(damaged),
         missing_forms=missing_forms,
         noninvariant_components=noninvariant)
