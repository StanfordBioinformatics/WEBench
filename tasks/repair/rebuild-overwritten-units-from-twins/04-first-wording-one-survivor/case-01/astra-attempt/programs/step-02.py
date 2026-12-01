# WHY: Enumerate the permutation group and classify effective affine weight vectors by exact group orbits.
import numpy as np
from collections import defaultdict, deque
D=np.load("/work/original_arrays.npz")
A=D["W1"]*np.abs(D["W2"].reshape(-1,1))
c=D["b1"]*np.abs(D["W2"].ravel())
gens=[tuple(np.argmax(g,axis=0)) for g in D["gens"]]
identity=tuple(range(12))
group={identity}; todo=deque([identity])
while todo:
    p=todo.popleft()
    for q in gens:
        r=tuple(p[q[j]] for j in range(12))
        if r not in group:
            group.add(r); todo.append(r)
            assert len(group)<100000
group=sorted(group)
G=np.array(group)
print("Group size:",len(G))
print("Coordinate orbits:", sorted(set(tuple(sorted(set(G[:,i]))) for i in range(12))))
classes=defaultdict(list)
for u in range(36):
    key=min(tuple(np.r_[A[u,p],c[u]]) for p in G)
    classes[key].append(u)
for n,(key,units) in enumerate(classes.items()):
    orb=set(tuple(np.r_[np.array(key[:-1])[p],key[-1]]) for p in G)
    print("Class",n,"units",units,"orbit size",len(orb),"effective bias",key[-1])
    print("canonical row",key[:-1])
print("Exact effective-row duplicates")
dup=defaultdict(list)
for u in range(36): dup[tuple(np.r_[A[u],c[u]])].append(u)
for key,units in dup.items():
    if len(units)>1: print(units, "signs",np.sign(D["W2"][0,units]))
np.savez("/work/structure.npz",G=G,A=A,c=c)
