# WHY: Restore the three incomplete permutation orbits using signed, output-scaled weight vectors, then verify the repair algebraically.
import numpy as np
from collections import Counter
D=np.load("/work/given.npz")
S=np.load("/work/structure.npz")
Q=S["Q"]
group=S["group"]
c=D["W2"].ravel()
damaged=[5,10,11,15,18,19,21,28,36]
assignments={7:[5,11,15],24:[21,28,36],32:[10,18,19]}
newW=D["W1"].copy()
newb=D["b1"].copy()

for representative, slots in assignments.items():
    q=Q[representative]
    orb=sorted({tuple(np.r_[q[:-1]@P,q[-1]]) for P in group})
    assert len(orb)==4
    missing=[np.array(t,dtype=np.float64) for t in orb if t!=tuple(q)]
    assert len(missing)==len(slots)
    for u,target in zip(slots,missing):
        assert np.sign(c[u])==np.sign(c[representative])
        newW[u]=target[:-1]/abs(c[u])
        newb[u]=target[-1]/abs(c[u])
        print(f"Unit {u}: missing orbit member from representative {representative}")

changed=np.flatnonzero(np.any(newW!=D["W1"],axis=1)|(newb!=D["b1"]))
assert changed.tolist()==damaged
healthy=np.setdiff1d(np.arange(37),damaged)
assert np.array_equal(newW[healthy],D["W1"][healthy])
assert np.array_equal(newb[healthy],D["b1"][healthy])
assert np.isfinite(newW).all() and np.isfinite(newb).all()
assert np.max(np.abs(newW))<=1e6 and np.max(np.abs(newb))<=1e6

newQ=np.c_[newW,newb]*np.abs(c[:,None])
def signature(a):
    return Counter((int(np.sign(c[i])),tuple(a[i])) for i in range(37))
original_signature=signature(newQ)
for P in group:
    transformed=np.c_[newQ[:,:-1]@P,newQ[:,-1]]
    assert signature(transformed)==original_signature

np.savez("/work/answer.npz",W1=newW.astype(np.float64),b1=newb.astype(np.float64))
print("Changed units:",changed.tolist())
print("Unchanged units:",healthy.tolist())
print("Exact signed-weight multiset invariance verified for all",len(group),"group elements.")
print("Maximum submitted magnitude:",max(np.abs(newW).max(),np.abs(newb).max()))
print("Saved /work/answer.npz")
