# WHY: Examine the incomplete four-element weight orbits and identify compatible repair slots by fixed output signs.
import numpy as np
from collections import defaultdict
d=np.load("/work/given.npz")
s=np.load("/work/structure.npz")
G=s["G"];T=s["T"];c=d["W2"].ravel()
np.set_printoptions(linewidth=220, suppress=True)
fixed=sorted(set(tuple(sorted(set(G[:,i]))) for i in range(12)))
print("coordinate orbits:",fixed)
triples=sorted(set(tuple([int(p[0]),int(p[7]),int(p[6])]) for p in G))
print("orbit of exceptional coordinate triple (0,7,6):",triples)
for i in [20,28]:
    forms=sorted(set(tuple(np.r_[T[i,p],T[i,-1]]) for p in G))
    print("\nAnchor",i,"sign",np.sign(c[i]),"number of forms",len(forms))
    for j,f in enumerate(forms):
        present=[u for u in range(34) if np.array_equal(T[u],f)]
        print(" form",j,"present",present, np.array(f))
    stabilized=[p.tolist() for p in G if np.array_equal(T[i,:12][p],T[i,:12])]
    print("stabilizer:",stabilized)
protected=[0,1,2,4,5,7,8,9,10,11,12,13,14,16,18,19,21,22,23,24,25,27,29,30,31,32]
other=sorted(set(range(34))-set(protected))
print("\nResidual units:",other)
print("Residual negative slots:",[i for i in other if c[i]<0])
print("Residual positive slots:",[i for i in other if c[i]>0])
for i in [3,6,15,17,26,33]:
    distances=[]
    for anchor in [20,28]:
        forms=np.array(sorted(set(tuple(np.r_[T[anchor,p],T[anchor,-1]]) for p in G)))
        distances.append((anchor, np.min(np.count_nonzero(forms!=T[i],axis=1)), float(np.min(np.linalg.norm(forms-T[i],axis=1)))))
    print("unit",i,"four-orbit weight distances",distances)
print("\nHistogram aliases for isolated rows:")
for i,anchor in [(6,7),(26,0)]:
    print(i,"vs",anchor,"same full affine histogram:",np.array_equal(np.sort(T[i]),np.sort(T[anchor])))
    print("position-wise equality count:",np.count_nonzero(T[i]==T[anchor]))
    print("same per-coordinate-orbit histograms:",
          [np.array_equal(np.sort(T[i,list(o)]),np.sort(T[anchor,list(o)])) for o in fixed])
