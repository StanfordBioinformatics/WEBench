# WHY: Repair eight anomalous units by completing the exact weight-permutation orbits of intact units 1 and 5.
import numpy as np
from collections import Counter
D=np.load("/work/original_arrays.npz")
S=np.load("/work/structure.npz")
G,A,c=S["G"],S["A"],S["c"]
w2=D["W2"].ravel()
damaged=np.array([3,22,24,25,26,28,34,35])
missing=[]
for seed in (1,5):
    orbit=sorted(set(tuple(np.r_[A[seed,p],c[seed]]) for p in G))
    known={tuple(np.r_[A[u],c[u]]) for u in range(36) if u not in damaged}
    absent=[v for v in orbit if v not in known]
    print("Seed",seed,"orbit size",len(orbit),"missing",len(absent))
    missing.extend(absent)
assert len(missing)==len(damaged)==int(D["num_damaged"][0])
W1=D["W1"].copy()
b1=D["b1"].copy()
for u,v in zip(damaged,missing):
    assert w2[u]>0
    W1[u]=np.array(v[:-1])/w2[u]
    b1[u]=v[-1]/w2[u]
changed=np.flatnonzero(np.any(W1!=D["W1"],axis=1)|(b1!=D["b1"]))
assert np.array_equal(changed,damaged)
assert np.isfinite(W1).all() and np.isfinite(b1).all()
assert max(np.abs(W1).max(),np.abs(b1).max())<=1e6
effective=W1*np.abs(w2[:,None])
bias=b1*np.abs(w2)
def signature(p):
    return Counter((float(np.sign(w2[u])), *effective[u,p], float(bias[u])) for u in range(36))
reference=signature(np.arange(12))
assert all(signature(p)==reference for p in G)
np.savez("/work/answer.npz",W1=W1.astype(np.float64),b1=b1.astype(np.float64))
print("Changed units:",changed.tolist())
print("Exact weighted-row multiset invariance verified for all",len(G),"group elements.")
print("All other rows and biases are entrywise unchanged.")
print("Saved /work/answer.npz; no network evaluations performed.")
