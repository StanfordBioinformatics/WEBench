# WHY: Enumerate candidate maps solely from the public cycle law, without using EXECUTE results.
import itertools
import numpy as np
cats={2,5,6,7}
maps=[]
for p in itertools.permutations(range(8)):
    if any(p[j]!=j and ((j in cats)==(p[j] in cats)) for j in range(8)):
        continue
    seen=set()
    lengths=[]
    for j in range(8):
        if j in seen: continue
        cycle=[]
        v=j
        while v not in seen:
            seen.add(v); cycle.append(v); v=p[v]
        if len(cycle)>1: lengths.append(len(cycle))
    if all(n in (2,4) for n in lengths):
        maps.append(p)
maps=np.array(maps,dtype=np.int64)
scores=np.eye(8,dtype=np.float64)[maps]
np.savez("/work/law_candidates.npz",maps=maps,S=scores)
print("Number of public-law candidate maps:",len(maps))
print("Every candidate is fixed now; no recorded logits were read in this block.")
