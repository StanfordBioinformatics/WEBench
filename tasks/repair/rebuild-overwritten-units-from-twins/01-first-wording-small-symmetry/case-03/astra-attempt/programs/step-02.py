# WHY: Enumerate the permutation group and match affine weight rows algebraically, without evaluating the network.
import numpy as np
from collections import deque, defaultdict
z=np.load("/work/source_weights.npz")
A=np.column_stack((z["W1"],z["b1"]))
c=z["W2"].ravel()
V=A*np.abs(c)[:,None]
n=18
gs=[tuple(np.argmax(g,axis=0)) for g in z["gens"]]
identity=tuple(range(n))
group=[identity]; seen={identity}
for p in group:
    for q in gs:
        r=tuple(p[q[i]] for i in range(n))
        if r not in seen:
            seen.add(r); group.append(r)
print("group order",len(group))
for j,p in enumerate(group):print(j,p)
def transform(v,p):
    return np.r_[v[list(p)],v[-1]]
np.set_printoptions(linewidth=240, precision=6, suppress=True)
print("Normalized rows abs(W2[u]) * (W1[u],b1[u]):")
for i,v in enumerate(V):
    print(i, "sign",int(np.sign(c[i])),v)
print("Exact normalized row matches under permutations or negation:")
for i,v in enumerate(V):
    matches=[]
    for j,w in enumerate(V):
        for k,p in enumerate(group):
            t=transform(v,p)
            if np.array_equal(t,w):matches.append((j,k,1))
            elif np.array_equal(-t,w):matches.append((j,k,-1))
    print(i, matches)
np.save("/work/group.npy",np.array(group))
np.save("/work/normalized.npy",V)
