# WHY: Reconstruct missing orbit members using ReLU homogeneity and check exact weight-level symmetry and orientation ambiguity.
import numpy as np
from collections import defaultdict
D = np.load("/work/source_weights.npz")
G = np.load("/work/group.npy")
A, b, c = D["W1"].copy(), D["b1"].copy(), D["W2"][0]
V = np.column_stack((A,b))*np.abs(c[:,None])
damaged = [6,7,30,36]
def orbit(v):
    return sorted({tuple(np.r_[v[:-1][p],v[-1]]) for p in G})
def missing_from(seed):
    O = orbit(V[seed])
    present = {tuple(v) for u,v in enumerate(V) if u not in damaged}
    return [np.array(v) for v in O if v not in present]
neg_missing = missing_from(0)
pos_missing = missing_from(10)
assert len(neg_missing)==2 and len(pos_missing)==2
new_vectors = []
new_signs = []
for units,vs in [([6,30],neg_missing),([7,36],pos_missing)]:
    for u,v in zip(units,vs):
        A[u] = v[:-1]/abs(c[u])
        b[u] = v[-1]/abs(c[u])
        assert np.array_equal(np.r_[A[u],b[u]]*abs(c[u]),v)
        new_vectors.append(v)
        new_signs.append(np.sign(c[u]))
        print("Repaired unit",u,"bias",b[u],"row",A[u])
changed = np.where(np.any(A!=D["W1"],axis=1)|(b!=D["b1"]))[0]
assert np.array_equal(changed,np.array(damaged))
print("Changed units:",changed)

# These signatures represent signed hinge terms, not evaluations at inputs.
R = np.column_stack((A,b))*np.abs(c[:,None])
terms = defaultdict(int)
for u,v in enumerate(R):
    terms[tuple(v)] += int(np.sign(c[u]))
for p in G:
    transformed = defaultdict(int)
    for v,s in terms.items():
        transformed[tuple(np.r_[np.array(v[:-1])[p],v[-1]])] += s
    assert dict(transformed)==dict(terms)
print("Exact signed-term orbit closure: passed for all",len(G),"permutations")

# Reversing a hinge changes only its affine term. Enumerate the 16
# possible reversal subsets and test whether their linear differences
# are fixed by the group, using dyadic weight arithmetic.
M = np.array(new_vectors)
s = np.array(new_signs)
valid_masks = []
min_nonzero_residual = float("inf")
for mask in range(16):
    flip = np.array([(mask>>i)&1 for i in range(4)])
    delta = -np.sum((flip*s)[:,None]*M,axis=0)
    residual = max(np.max(np.abs(delta[:-1][p]-delta[:-1])) for p in G)
    if residual==0:
        valid_masks.append(mask)
    else:
        min_nonzero_residual=min(min_nonzero_residual,residual)
print("Invariant reversal masks:",valid_masks,"(0 means no reversals)")
print("Smallest nonzero reversal residual:",min_nonzero_residual)
assert valid_masks==[0]
assert np.isfinite(A).all() and np.isfinite(b).all()
assert max(np.max(np.abs(A)),np.max(np.abs(b)))<=1e6
np.savez("/work/answer.npz",W1=A.astype(np.float64),b1=b.astype(np.float64))
