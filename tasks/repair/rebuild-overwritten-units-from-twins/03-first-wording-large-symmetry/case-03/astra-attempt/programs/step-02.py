# WHY: Enumerate the permutation group and classify effective affine weights into exact symmetry orbits, without evaluating any network.
import numpy as np
from collections import defaultdict
D = np.load("/work/given.npz")
A = np.column_stack([D["W1"], D["b1"]])
c = D["W2"].ravel()
E = A * np.abs(c[:, None])
gens = [tuple(np.argmax(g, axis=0)) for g in D["gens"]]
ident = tuple(range(13))
group = {ident}
todo = [ident]
while todo:
    p = todo.pop()
    for q in gens:
        r = tuple(p[i] for i in q)
        if r not in group:
            group.add(r); todo.append(r)
group = sorted(group)
print("Group order:",len(group))
print("Generators:",gens)
print("Coordinate orbits:")
seen=set()
for i in range(13):
    if i not in seen:
        orb=sorted({p[i] for p in group})
        print(orb)
        seen.update(orb)
def key(a,p):
    return tuple(a[list(p)])+(float(a[-1]),)
def orb(a):
    return {key(a,p) for p in group}
classes=defaultdict(list)
for u,a in enumerate(E):
    classes[min(orb(a))].append(u)
for j,(k,us) in enumerate(classes.items()):
    print("\nclass",j,"members",us,"orbit size",len(orb(np.array(k))))
    for u in us:
        print(u,"sign",int(np.sign(c[u])),"E",E[u])
np.savez("/work/structure.npz",E=E,group=np.array(group),signs=np.sign(c))
