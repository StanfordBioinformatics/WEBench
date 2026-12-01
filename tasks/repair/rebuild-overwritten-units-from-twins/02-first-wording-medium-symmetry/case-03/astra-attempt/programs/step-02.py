# WHY: Compare effective incoming weights under the generator, using exact weight identities only.
import numpy as np
import networkx as nx
z = np.load("/work/given.npz")
A,b,c,P = z["W1"],z["b1"],z["W2"].ravel(),z["gens"][0]
p = np.argmax(P,axis=1)
seen=set(); cycles=[]
for i in range(18):
    if i not in seen:
        cyc=[]; j=i
        while j not in seen:
            seen.add(j); cyc.append(j); j=p[j]
        cycles.append(cyc)
print("permutation cycles:", cycles)
powers=[np.eye(18)]
while not np.array_equal(powers[-1]@P,np.eye(18)):
    powers.append(powers[-1]@P)
print("group order:",len(powers))
V=np.column_stack((A,b))*np.abs(c[:,None])
def orbit(v):
    vs=[]
    for Q in powers:
        t=np.r_[v[:18]@Q,v[18]]
        if not any(np.array_equal(t,w) for w in vs):
            vs.append(t)
    return vs
keys={}
for i,v in enumerate(V):
    key=min(tuple(t) for t in orbit(v))
    keys.setdefault(key,[]).append(i)
for k,inds in keys.items():
    base=V[inds[0]]; orb=orbit(base)
    slots=[[i for i in range(40) if np.array_equal(V[i],t)] for t in orb]
    print("orbit base",inds[0], "size",len(orb),"bias",base[-1],
          "members",inds,"signs",np.sign(c[inds]).tolist(),"slots",slots)
print("\nEqual bias and weight multisets:")
ks={}
for i,v in enumerate(V):
    k=tuple(np.r_[np.sort(v[:18]),v[18]])
    ks.setdefault(k,[]).append(i)
for inds in ks.values(): print(inds)
np.savez("/work/analysis.npz",V=V,powers=np.array(powers))
