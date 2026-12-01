# WHY: Construct the uniquely determined function by completing its weight orbits; verify exact preservation and symmetry.
import numpy as np
from collections import Counter

z=np.load("/work/given.npz")
r=np.load("/work/recovery.npz")
A=z["W1"].copy(); b=z["b1"].copy()
c=z["W2"].ravel(); P=z["gens"][0]

# Same-sign damaged units are interchangeable after positive rescaling.
assignment={0:34, 2:19, 5:23, 8:21, 11:39}
for base,v,s in zip(r["bases"],r["missing"],r["signs"]):
    u=assignment[int(base)]
    assert np.sign(c[u])==s
    A[u]=v[:18]/abs(c[u])
    b[u]=v[18]/abs(c[u])
    print("Damaged unit",u,"receives missing member of orbit",int(base))

changed=np.flatnonzero(np.any(A!=z["W1"],axis=1)|(b!=z["b1"]))
assert np.array_equal(changed,r["damaged"])
untouched=np.setdiff1d(np.arange(40),changed)
assert np.array_equal(A[untouched],z["W1"][untouched])
assert np.array_equal(b[untouched],z["b1"][untouched])

V=np.column_stack((A,b))*np.abs(c[:,None])
VP=np.column_stack((V[:,:18]@P,V[:,18]))
def signed_multiset(X):
    return Counter((int(np.sign(c[i])),*map(float,X[i])) for i in range(40))
assert signed_multiset(V)==signed_multiset(VP)
assert A.dtype==b.dtype==np.dtype("float64")
assert np.isfinite(A).all() and np.isfinite(b).all()
assert max(np.max(np.abs(A)),np.max(np.abs(b)))<=1e6

np.savez("/work/answer.npz",W1=A,b1=b)
print("Changed units:",changed.tolist())
print("Exact signed orbit symmetry: verified")
print("All 35 undamaged units: unchanged")
print("Largest submitted magnitude:",max(np.max(np.abs(A)),np.max(np.abs(b))))
print("Saved /work/answer.npz")
