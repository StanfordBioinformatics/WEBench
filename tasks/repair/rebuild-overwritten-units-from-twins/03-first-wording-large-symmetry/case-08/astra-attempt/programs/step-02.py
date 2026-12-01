# WHY: Group closure and exact scaled-weight comparisons reveal symmetry defects without evaluating any activations.
import numpy as np
from collections import defaultdict
D=np.load("/work/given.npz")
A=np.c_[D["W1"],D["b1"]]*np.abs(D["W2"].ravel())[:,None]
gens=[np.argmax(g,axis=1) for g in D["gens"]]
group={tuple(range(18))}
todo=list(group)
while todo:
    p=np.array(todo.pop())
    for g in gens:
        q=tuple(p[g])
        if q not in group:
            group.add(q);todo.append(q)
G=np.array(sorted(group))
print("group size",len(G))
print("coordinate orbits",sorted(set(tuple(sorted(set(G[:,i]))) for i in range(18))))
def orbit(a):
    return sorted(set(tuple(np.r_[a[p],a[-1]]) for p in G))
clusters=defaultdict(list)
for u,a in enumerate(A):
    clusters[tuple(orbit(a)[0])].append(u)
np.set_printoptions(linewidth=230, suppress=True)
for j,(key,units) in enumerate(clusters.items()):
    o=orbit(np.array(key))
    have=defaultdict(list)
    for u in units: have[tuple(A[u])].append(u)
    print("\ncluster",j,"units",units,"orbit size",len(o),"unique present",len(have),"missing",len(o)-len(have))
    print("canonical:", np.array(key))
    print("multiplicities:", list(have.values()))
print("\nScaled biases",[(u,A[u,-1]) for u in range(46)])
np.savez("/work/algebra.npz", A=A,G=G)
