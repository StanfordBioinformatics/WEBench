# WHY: Enumerate map candidates from the public cycle law and compare only their
# weight geometry. This constructs candidates before any behavioral measurements.
import numpy as np, itertools, json
cats=(0,1,3,5); dogs=(2,4,6,7)
A=W["fc2_w"]@W["fc1_w"]
A=A-A.mean(0)
C=A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1))
schemes=[]; maps=set()
for pd in itertools.permutations(dogs):
    for pc in itertools.permutations(cats):
        s=list(range(8))
        for c,d in zip(cats,pd):s[c]=d
        for d,c in zip(dogs,pc):s[d]=c
        cycles=[]; unseen=set(range(8))
        while unseen:
            j=min(unseen); cy=[];k=j
            while k not in cy:
                cy.append(k);unseen.remove(k);k=s[k]
            cycles.append(cy)
        if any(len(c)>4 for c in cycles):continue
        score=sum(C[j,s[j]] for j in range(8))
        schemes.append((float(score),s,cycles))
        for mask in range(1<<len(cycles)):
            f=list(range(8))
            for t,cy in enumerate(cycles):
                if mask>>t&1:
                    for j in cy:f[j]=s[j]
            maps.add(tuple(f))
schemes.sort(reverse=True)
print("Allowed schemes",len(schemes),"distinct modal-map candidates",len(maps))
for score,s,cycles in schemes[:12]:
    print(round(score,4),cycles)
np.save("/work/map_candidates.npy",np.array(sorted(maps),dtype=np.int64))
with open("/work/schemes.json","w") as f:json.dump(schemes,f)
