# WHY: Find exact permutation-orbit and signed-hyperplane relationships using weights only.
import numpy as np
from collections import defaultdict, deque
D=np.load("/work/given.npz")
A=np.c_[D["W1"],D["b1"]]
c=D["W2"][0]
B=np.abs(c[:,None])*A
gens=[tuple(np.argmax(g,axis=0)) for g in D["gens"]]
identity=tuple(range(16))
group={identity}
queue=deque([identity])
while queue:
    p=queue.popleft()
    for q in gens:
        r=tuple(p[q[i]] for i in range(16))
        if r not in group:
            group.add(r); queue.append(r)
    if len(group)>100000:
        raise RuntimeError("group too large")
group=sorted(group)
print("group size",len(group))
print("coordinate orbits", sorted(set(tuple(sorted({p[i] for p in group})) for i in range(16))))
def key(v):
    return tuple(v)
def orbit(v, signed=False):
    vs=[np.r_[v[list(p)],v[-1]] for p in group]
    if signed: vs += [-x for x in vs]
    return {key(x) for x in vs}
for signed in [False,True]:
    classes=defaultdict(list)
    for u,v in enumerate(B):
        classes[min(orbit(v,signed))].append(u)
    print("Effective-vector classes, allowing sign:",signed)
    for k,us in classes.items():
        print("units",us, "out signs",np.sign(c[us]).astype(int).tolist(),
              "effective biases",B[us,-1].tolist(),"orbit size",len(orbit(np.array(k),signed)))
# Also normalize augmented vectors to disregard any proportionality scale.
classes=defaultdict(list)
def primitive(v):
    a=np.rint(v*65536).astype(np.int64)
    a//=np.gcd.reduce(a)
    if a[np.flatnonzero(a)[0]]<0: a=-a
    return a
for u,v in enumerate(A):
    classes[min(orbit(primitive(v),True))].append(u)
print("Projective hyperplane classes:")
for k,us in classes.items():
    print(us,"orbit",len(orbit(np.array(k),True))//2)
print("Effective rows B=abs(W2)*[W1,b1]:")
for u,row in enumerate(B):
    print(u, "+" if c[u]>0 else "-", row)
np.savez("/work/structure.npz", group=np.array(group), B=B, c=c)
