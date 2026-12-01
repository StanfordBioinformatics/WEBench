# WHY: Enumerate the permutation group and compare scaled incoming weights by exact orbit membership.
import numpy as np
from collections import defaultdict
z = np.load("/work/source_weights.npz")
w,b,c = z["W1"],z["b1"],z["W2"].ravel()
pgen = [np.argmax(g,axis=0) for g in z["gens"]]
ident = tuple(range(w.shape[1]))
group = {ident}
todo = [ident]
while todo:
    p = np.array(todo.pop())
    for q in pgen:
        r = tuple(p[q])
        if r not in group:
            group.add(r); todo.append(r)
G = np.array(sorted(group))
print("group size", len(G))
a = np.c_[w,b]*np.abs(c)[:,None]
def orbit(v):
    return {tuple(np.r_[v[:-1][p],v[-1]]) for p in G}
families = defaultdict(list)
for i,v in enumerate(a):
    families[min(orbit(v))].append(i)
for n,(rep,inds) in enumerate(families.items()):
    orb=orbit(np.array(rep))
    present = defaultdict(list)
    for i in inds:
        present[tuple(a[i])].append(i)
    print("family",n,"units",inds,"orbit size",len(orb),"present",len(present),"bias",rep[-1])
    print("multiplicities", list(present.values()))
    print("canonical weights",rep)
print("normalized bias groups:")
for t in sorted(set(a[:,-1])):
    print(t,np.where(a[:,-1]==t)[0].tolist())
np.savez("/work/orbit_data.npz", G=G, a=a)
