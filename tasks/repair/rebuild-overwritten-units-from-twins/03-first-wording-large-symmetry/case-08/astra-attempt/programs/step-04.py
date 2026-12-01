# WHY: Complete the exact weight orbits using only the six identified damaged units, then verify algebraic invariance and unchanged rows.
import numpy as np
from collections import Counter
D=np.load("/work/given.npz")
C=np.load("/work/completion.npz")
W1=D["W1"].copy()
b1=D["b1"].copy()
v=D["W2"].ravel()
assignment=[23,13,0,15,30,33]
for u,a in zip(assignment,C["missing"]):
    assert v[u]<0
    W1[u]=a[:18]/abs(v[u])
    b1[u]=a[18]/abs(v[u])
changed=np.flatnonzero(np.any(W1!=D["W1"],axis=1)|(b1!=D["b1"]))
assert np.array_equal(changed,C["damaged"])
good=np.setdiff1d(np.arange(46),changed)
assert np.array_equal(W1[good],D["W1"][good])
assert np.array_equal(b1[good],D["b1"][good])
A=np.c_[W1,b1]*np.abs(v)[:,None]
def multiset(B):
    return Counter((float(np.sign(v[u])),*B[u].tolist()) for u in range(46))
base=multiset(A)
for g in D["gens"]:
    p=np.argmax(g,axis=1)
    transformed=np.c_[A[:,p],A[:,-1]]
    assert multiset(transformed)==base
assert W1.dtype==b1.dtype==np.float64
assert np.isfinite(W1).all() and np.isfinite(b1).all()
assert max(np.max(np.abs(W1)),np.max(np.abs(b1)))<=1e6
np.savez("/work/answer.npz",W1=W1,b1=b1)
print("Changed units:",changed.tolist())
print("All other rows and biases are exactly unchanged.")
print("Exact signed, scaled weight-multiset invariance verified for both generators.")
print("Maximum magnitude:",max(np.max(np.abs(W1)),np.max(np.abs(b1))))
print("Saved /work/answer.npz")
