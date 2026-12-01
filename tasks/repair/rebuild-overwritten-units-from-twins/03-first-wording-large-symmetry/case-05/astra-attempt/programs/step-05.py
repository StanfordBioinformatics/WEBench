# WHY: Write the orbit-completion repair and certify it using exact weight comparisons, without network evaluation.
import numpy as np
from collections import Counter
D=np.load("/work/given.npz")
C=np.load("/work/completion.npz")
c=D["W2"][0]
W1=D["W1"].copy()
b1=D["b1"].copy()
suspects=C["suspects"]
assignments=[]
for sign in (-1,1):
    slots=[int(u) for u in suspects if np.sign(c[u])==sign]
    rows=C["missing"][C["signs"]==sign]
    assert len(slots)==len(rows)
    for u,row in zip(slots,rows):
        W1[u]=row[:16]/abs(c[u])
        b1[u]=row[-1]/abs(c[u])
        assignments.append((u,sign,float(row[-1])))
changed=np.flatnonzero(np.any(W1!=D["W1"],axis=1)|(b1!=D["b1"]))
assert np.array_equal(changed,np.sort(suspects))
untouched=np.setdiff1d(np.arange(34),suspects)
assert np.array_equal(W1[untouched],D["W1"][untouched])
assert np.array_equal(b1[untouched],D["b1"][untouched])
assert W1.dtype==b1.dtype==np.float64
assert np.isfinite(W1).all() and np.isfinite(b1).all()
assert max(np.max(np.abs(W1)),np.max(np.abs(b1)))<=1e6
B=np.abs(c[:,None])*np.c_[W1,b1]
def signatures(rows):
    return Counter((int(np.sign(c[u])),tuple(row)) for u,row in enumerate(rows))
base=signatures(B)
for k,g in enumerate(D["gens"]):
    perm=np.argmax(g,axis=0)
    transformed=np.c_[B[:,perm],B[:,-1]]
    assert signatures(transformed)==base
    print("Generator",k,": exact signed effective-row multiset closure")
np.savez("/work/answer.npz",W1=W1,b1=b1)
print("Assignments (unit, outgoing sign, effective bias):",sorted(assignments))
print("Changed units:",changed.tolist())
print("All other rows and biases exactly unchanged.")
print("Saved /work/answer.npz; no network-output tests performed.")
