# WHY: Validate the repair through exact weight symmetry and unchanged-row comparisons, without evaluating any network.
import numpy as np
from collections import Counter
D=np.load("/work/given.npz")
C=np.load("/work/answer.npz")
A=np.column_stack([C["W1"],C["b1"]])
old=np.column_stack([D["W1"],D["b1"]])
c=D["W2"].ravel()
E=A*np.abs(c[:,None])
def multiset(e):
    return Counter((int(np.sign(c[u])),tuple(e[u])) for u in range(len(c)))
base=multiset(E)
for k,g in enumerate(D["gens"]):
    p=np.argmax(g,axis=0)
    transformed=np.column_stack([E[:,:18][:,p],E[:,18]])
    assert multiset(transformed)==base
    print("Generator",k,": exact signed-weight multiset invariance verified")
changed=np.flatnonzero(np.any(A!=old,axis=1))
assert np.array_equal(changed,[1,2,8,10,14,20])
protected=np.setdiff1d(np.arange(39),changed)
assert A[protected].tobytes()==old[protected].tobytes()
assert set(C.files)=={"W1","b1"}
assert C["W1"].shape==(39,18) and C["b1"].shape==(39,)
assert all(C[k].dtype==np.float64 for k in C.files)
assert np.all(np.isfinite(A)) and np.max(np.abs(A))<=1e6
print("Changed rows:",changed.tolist())
print("All 33 protected rows are bit-for-bit unchanged.")
print("Maximum submitted magnitude:",np.max(np.abs(A)))
print("No network outputs or activations were computed.")
