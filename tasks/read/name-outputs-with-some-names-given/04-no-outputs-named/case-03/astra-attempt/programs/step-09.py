# WHY: Exhaustively compare triple partitions using weight-row similarities, not network behavior.
import numpy as np
from itertools import combinations
D=np.load("/work/weights.npz")
F=D["fc2_w"]-D["fc2_w"].mean(0)
def cos(z):
    z=z/(np.linalg.norm(z,axis=1,keepdims=True)+1e-20)
    return z@z.T
Cs=[cos(F),cos(F@D["fc1_w"])]
def partitions(items):
    if not items:
        yield ()
        return
    first=items[0]
    for pair in combinations(items[1:],2):
        group=(first,)+pair
        rem=tuple(x for x in items if x not in group)
        for rest in partitions(rem):
            yield (group,)+rest
for name,C in zip(["fc2","head product"],Cs):
    ranked=[]
    for p in partitions(tuple(range(12))):
        score=sum(C[a,b] for group in p for a,b in combinations(group,2))
        ranked.append((score,p))
    ranked.sort(reverse=True)
    print(name,"top 8 weight-geometric partitions")
    for s,p in ranked[:8]: print(round(s,5),p)
# Save the current explicitly stated, uncertain semantic hypothesis as a valid fallback.
mapping=np.array([0,7,4,3,1,5,6,10,2,11,9,8])
S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),mapping]=1.0
np.savez("/work/answer.npz",S=S)
print("current unit-to-listed-breed mapping",mapping)
