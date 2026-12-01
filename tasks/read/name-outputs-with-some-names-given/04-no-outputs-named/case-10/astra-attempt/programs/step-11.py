# WHY: Exhaustively compare within-triplet assignments against fixed weight and trait similarities.
# The objective contains only supplied weights and the previously stated general-knowledge traits.
import numpy as np
from itertools import permutations, product
Q=np.load("/work/trait_crosscheck.npz")
sim=Q["weight_similarity"]; sem=Q["semantic_similarity"]
unit_groups=[(0,10,11),(1,4,5),(2,3,7),(6,8,9)]
breed_groups=[(1,2,9),(4,8,11),(6,7,10),(0,3,5)]
ranking=[]
for choices in product(*(list(permutations(g)) for g in breed_groups)):
    p=np.empty(12,dtype=int)
    for ug,bg in zip(unit_groups,choices):
        p[list(ug)]=bg
    val=np.sum(np.triu(sim*sem[np.ix_(p,p)],1))
    ranking.append((float(val),p))
ranking.sort(key=lambda z:-z[0])
for val,p in ranking[:20]:
    print(round(val,4),p.tolist())
base=Q["tentative_assignment"]
rank=next(i for i,(val,p) in enumerate(ranking) if np.array_equal(p,base))
print("Tentative assignment rank:",rank+1,"of",len(ranking))
print("Best score by identity of units 2, 3, 7:")
for b in permutations((6,7,10)):
    val,p=max((z for z in ranking if tuple(z[1][[2,3,7]])==b),key=lambda z:z[0])
    print(b,round(val,4),p.tolist())
