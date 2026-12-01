# WHY: Inspect learned filter geometry and group units using only weight similarities.
import numpy as np
from itertools import combinations
W=np.load("/work/weights.npz")
A=W["conv1_w"]
np.set_printoptions(precision=2,suppress=True,linewidth=160)
for i in [4,5,8,13,14,15,16,22,23,25,26]:
    print("\nfilter",i,"luminance kernel (RGB sum):\n",A[i].sum(0))
    print("R-B kernel:\n",A[i,0]-A[i,2])
F=W["fc2_w"]; F=F-F.mean(0)
D=F@W["fc1_w"]
def cosine(X):
    return X@X.T/np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1))
sim=(cosine(F)+cosine(D))/2
def partitions(items):
    if not items:
        yield ()
    else:
        a=items[0]
        for bc in combinations(items[1:],2):
            group=(a,)+bc
            rest=tuple(i for i in items if i not in group)
            for p in partitions(rest):
                yield (group,)+p
rank=[]
for p in partitions(tuple(range(12))):
    val=sum(sim[a,b] for g in p for a,b in combinations(g,2))
    rank.append((val,p))
print("\nTop weight-similarity triplet partitions:")
for val,p in sorted(rank,reverse=True)[:10]:
    print(round(val,4),p)
