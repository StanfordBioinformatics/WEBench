# WHY: Identify exact group orbits of weighted hyperplanes and incomplete orbit families.
import numpy as np
from collections import defaultdict, deque
z=np.load("/work/source_weights.npz")
w=z["W1"]; b=z["b1"]; c=z["W2"].ravel()
A=np.c_[w,b]*abs(c[:,None])
generators=[tuple(np.argmax(g,axis=0)) for g in z["gens"]]
identity=tuple(range(16))
group={identity}; queue=deque([identity])
while queue:
    p=queue.popleft()
    for g in generators:
        q=tuple(p[j] for j in g)
        if q not in group:
            group.add(q); queue.append(q)
G=np.array(sorted(group))
print("Group order",len(G))
print("Coordinate orbits",sorted(set(tuple(sorted(set(G[:,i]))) for i in range(16))))
def orbit(a, unoriented=False):
    arr=np.c_[a[:-1][G], np.full(len(G),a[-1])]
    if unoriented: arr=np.r_[arr,-arr]
    return {tuple(v) for v in arr}
families=defaultdict(list)
for i,a in enumerate(A):
    families[min(orbit(a,True))].append(i)
for k,units in families.items():
    orb=orbit(np.array(k))
    print("\nFamily units",units,"oriented orbit size",len(orb))
    for i in units:
        a=A[i]
        print("  unit",i,"sign",int(np.sign(c[i])),"effective b",a[-1],
              "orientation",1 if tuple(a) in orb else -1,
              "row",a[:-1])
print("\nDirect duplicate/opposite pairs:")
for i in range(34):
    for j in range(i):
        if np.array_equal(A[i],A[j]) or np.array_equal(A[i],-A[j]):
            print(j,i,"relative orientation",1 if np.array_equal(A[i],A[j]) else -1)
np.savez("/work/structure.npz", A=A, G=G)
