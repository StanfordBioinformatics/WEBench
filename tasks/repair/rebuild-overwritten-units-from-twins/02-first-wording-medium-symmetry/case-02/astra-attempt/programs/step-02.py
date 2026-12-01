# WHY: Find exact symmetry orbits of normalized affine weight rows, including sign-reversed matches.
import numpy as np
from collections import defaultdict
A = np.column_stack((W["W1"], W["b1"])) * np.abs(W["W2"][0])[:, None]
P = W["gens"][0]
Q = np.eye(18)
powers = []
while not powers or not np.array_equal(Q, np.eye(18)):
    powers.append(Q.copy())
    Q = Q @ P
    if len(powers) > 1000:
        raise RuntimeError("Unexpected group size")
def transformed(a, q):
    return np.r_[a[:18] @ q, a[18]]
def canon(a, signed=False):
    candidates = [transformed(a, q) for q in powers]
    if signed:
        candidates += [-v for v in candidates]
    return min(tuple(v) for v in candidates)
groups = defaultdict(list)
for i,a in enumerate(A):
    groups[canon(a)].append(i)
np.set_printoptions(linewidth=220, precision=8, suppress=True)
print("Group order:", len(powers))
print("Positive-scale orbit groups:")
for j,(key,units) in enumerate(groups.items()):
    a=A[units[0]]
    orbit = {tuple(transformed(a,q)) for q in powers}
    print("group",j,"units",units,"signs",np.sign(W["W2"][0,units]),"orbit size",len(orbit),"normalized bias",a[-1])
    for u in units:
        ks=[k for k,q in enumerate(powers) if np.array_equal(transformed(a,q),A[u])]
        print(" ",u,"powers relative to first:",ks)
print("Signed orbit groups:")
sgroups=defaultdict(list)
for i,a in enumerate(A):
    sgroups[canon(a,True)].append(i)
for units in sgroups.values():
    print(units)
print("Normalized affine rows:\n",A)
np.savez("/work/orbit_analysis.npz", A=A, powers=np.array(powers))
