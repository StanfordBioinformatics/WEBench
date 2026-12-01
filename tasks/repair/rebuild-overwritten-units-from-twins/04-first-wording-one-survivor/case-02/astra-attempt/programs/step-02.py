# WHY: Classify normalized incoming affine forms by group orbits, using only weight transformations.
import numpy as np
from collections import defaultdict, deque
d=np.load("/work/given.npz")
A=np.column_stack((d["W1"],d["b1"]))
c=d["W2"].ravel()
T=A*np.abs(c[:,None])
gens=[np.argmax(g,axis=0) for g in d["gens"]]
identity=tuple(range(12))
group={identity}
todo=deque([identity])
while todo:
    p=np.array(todo.popleft())
    for g in gens:
        q=tuple(p[g])
        if q not in group:
            group.add(q);todo.append(q)
G=np.array(sorted(group))
print("group order:",len(G))
print("coordinate orbits:", sorted(set(tuple(sorted(set(G[:,i]))) for i in range(12))))
def orb(t):
    return sorted(set(tuple(np.r_[t[p],t[-1]]) for p in G))
families=defaultdict(list)
for i,t in enumerate(T):
    key=min(orb(t))
    families[key].append(i)
np.set_printoptions(linewidth=200, precision=8, suppress=True)
for f,(key,ids) in enumerate(families.items()):
    O=orb(np.array(key))
    print("\nFamily",f,"members",ids,"orbit size",len(O),"signs",np.sign(c[ids]))
    print("canonical normalized affine:",key)
    seen=defaultdict(list)
    for i in ids:
        seen[tuple(T[i])].append(i)
    print("observed distinct:",len(seen),"duplicates:",[v for v in seen.values() if len(v)>1])
    print("missing orbit indices:",[j for j,t in enumerate(O) if t not in seen])
print("\nNormalized rows:")
for i,t in enumerate(T):
    print(i,"sign",int(np.sign(c[i])),t)
np.savez("/work/structure.npz", G=G, T=T)
