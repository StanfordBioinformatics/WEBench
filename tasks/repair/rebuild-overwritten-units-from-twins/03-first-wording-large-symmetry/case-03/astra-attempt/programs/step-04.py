# WHY: repair_and_verify — construct the forced symmetry completion and verify exact weight identities and untouched-row preservation.
import numpy as np
from collections import Counter
D=np.load("/work/given.npz")
S=np.load("/work/structure.npz")
M=np.load("/work/missing_effective_rows.npy")
damaged=np.array([1,8,10,32])
c=D["W2"].ravel()
assert np.all(c[damaged]<0)
A=np.column_stack([D["W1"],D["b1"]]).copy()
A[damaged]=M/np.abs(c[damaged,None])
W1=A[:,:13].copy()
b1=A[:,13].copy()
changed=np.flatnonzero(np.any(W1!=D["W1"],axis=1)|(b1!=D["b1"]))
assert np.array_equal(changed,damaged)
intact=np.setdiff1d(np.arange(40),damaged)
assert np.array_equal(W1[intact],D["W1"][intact])
assert np.array_equal(b1[intact],D["b1"][intact])
assert W1.dtype==b1.dtype==np.float64
assert np.isfinite(A).all() and np.max(np.abs(A))<=1e6

E=A*np.abs(c[:,None])
def signed_multiset(B):
    return Counter((int(np.sign(c[u])),)+tuple(B[u]) for u in range(40))
baseline=signed_multiset(E)
for p in S["group"]:
    transformed=np.column_stack([E[:,p],E[:,-1]])
    assert signed_multiset(transformed)==baseline
np.savez("/work/answer.npz",W1=W1,b1=b1)
print("Changed units:",changed.tolist())
print("All other rows and biases: exactly preserved")
print("Signed effective-weight multiset: invariant under all",len(S["group"]),"group elements")
print("Maximum submitted magnitude:",float(np.max(np.abs(A))))
print("Saved /work/answer.npz")
print("No network evaluations were performed.")
