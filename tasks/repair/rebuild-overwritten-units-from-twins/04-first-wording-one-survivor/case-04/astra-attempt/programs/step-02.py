# WHY: Classify effective incoming weights by exact permutation orbits, using ReLU's positive homogeneity; no network evaluations.
import numpy as np
D=np.load("/work/given.npz")
A=np.c_[D["W1"],D["b1"]]
c=D["W2"].ravel()
Q=A*np.abs(c[:,None])
gens=D["gens"].astype(int)
group=[np.eye(14,dtype=int)]
seen={tuple(group[0].ravel())}
for P in group:
    for G in gens:
        T=P@G
        key=tuple(T.ravel())
        if key not in seen:
            seen.add(key); group.append(T)
print("Group size:",len(group))
print("Coordinate orbits:")
unseen=set(range(14))
while unseen:
    j=min(unseen)
    orb=sorted({int(np.argmax(P[j])) for P in group})
    print(orb)
    unseen-=set(orb)
def orbit(q):
    return {tuple(np.r_[q[:-1]@P,q[-1]]) for P in group}
classes={}
for i,q in enumerate(Q):
    key=min(orbit(q))
    classes.setdefault(key,[]).append(i)
for k, inds in classes.items():
    orb=orbit(np.array(k))
    print("\nunits",inds, "signs",np.sign(c[inds]).astype(int).tolist(),
          "orbit size",len(orb),"distinct rows",len({tuple(Q[i]) for i in inds}))
    print("representative:",np.array(k))
    print("stabilizer sizes:",[sum(np.array_equal(Q[i,:-1]@P,Q[i,:-1]) for P in group) for i in inds])
print("\nEffective weights:")
for i,q in enumerate(Q):
    print(i, "+" if c[i]>0 else "-",q)
np.savez("/work/structure.npz",Q=Q,group=np.array(group))
