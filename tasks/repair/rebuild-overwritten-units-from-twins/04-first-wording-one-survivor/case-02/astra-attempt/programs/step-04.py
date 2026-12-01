# WHY: REPAIR_AND_CERTIFY completes the two four-element weight orbits and checks exact signed-orbit closure without evaluating the network.
import numpy as np
from collections import Counter
d=np.load("/work/given.npz")
G=np.load("/work/structure.npz")["G"]
W1=d["W1"].copy()
b1=d["b1"].copy()
c=d["W2"].ravel()
T=np.column_stack((W1,b1))*np.abs(c[:,None])
repairs={20:[15,17,33],28:[3,6,26]}
for anchor,slots in repairs.items():
    orbit=sorted(set(tuple(np.r_[T[anchor,p],T[anchor,-1]]) for p in G))
    missing=[np.array(t) for t in orbit if not any(np.array_equal(t,r) for r in T)]
    assert len(missing)==len(slots)==3
    for u,t in zip(slots,missing):
        assert np.sign(c[u])==np.sign(c[anchor])
        affine=t/abs(c[u])
        W1[u]=affine[:12]
        b1[u]=affine[-1]
        print("Repaired row",u,"from anchor",anchor,"normalized affine",t)
changed=np.flatnonzero(np.any(W1!=d["W1"],axis=1)|(b1!=d["b1"]))
assert changed.tolist()==[3,6,15,17,26,33]
assert len(changed)==int(d["num_damaged"][0])
protected=np.setdiff1d(np.arange(34),changed)
assert np.array_equal(W1[protected],d["W1"][protected])
assert np.array_equal(b1[protected],d["b1"][protected])
assert np.isfinite(W1).all() and np.isfinite(b1).all()
assert max(np.max(np.abs(W1)),np.max(np.abs(b1)))<=1e6
S=np.column_stack((W1,b1))*np.abs(c[:,None])
def signed_multiset(T):
    return Counter((int(np.sign(c[u])),tuple(T[u])) for u in range(34))
baseline=signed_multiset(S)
for p in G:
    transformed=np.column_stack((S[:,:12][:,p],S[:,-1]))
    assert signed_multiset(transformed)==baseline
print("Exact signed affine-form closure verified for all",len(G),"group elements.")
print("Changed rows:",changed.tolist())
print("All other rows and biases are exactly preserved.")
print("Maximum submitted magnitude:",max(np.max(np.abs(W1)),np.max(np.abs(b1))))
np.savez("/work/answer.npz",W1=W1,b1=b1)
