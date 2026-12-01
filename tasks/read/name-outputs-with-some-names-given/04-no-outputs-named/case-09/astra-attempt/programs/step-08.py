# WHY: Enumerate partitions of classifier weight rows into four triples and
# score only their weight-space similarities. No behavioral data is involved.
import numpy as np
from itertools import combinations
np.set_printoptions(precision=2,suppress=True,linewidth=160)
F=W["fc2_w"]-W["fc2_w"].mean(axis=0)
D=np.load("/work/class_weight_directions.npz")
mats={}
for name,a in [("fc2",F)]+[(f"level{i}",D[f"d{i}"]) for i in [6,5,4,3,2,1]]:
    a=a-a.mean(axis=0)
    z=a/np.linalg.norm(a,axis=1,keepdims=True)
    mats[name]=z@z.T
    if name in ("level6","level5"):
        print(name,"cosines:\n",mats[name])
def partitions(rest):
    if not rest:
        yield ()
        return
    a=rest[0]
    for b,c in combinations(rest[1:],2):
        tail=tuple(x for x in rest if x not in (a,b,c))
        for p in partitions(tail):
            yield ((a,b,c),)+p
P=list(partitions(tuple(range(12))))
saved={}
for name,m in list(mats.items())[:5]+[("head_average",(mats["fc2"]+mats["level6"]+mats["level5"])/3)]:
    scores=np.array([sum(m[a,b]+m[a,c]+m[b,c] for a,b,c in p) for p in P])
    ids=np.argsort(scores)[-8:][::-1]
    print(name,"top partitions:")
    for i in ids: print(round(scores[i],4),P[i])
    saved[name]=m
np.savez("/work/weight_similarities.npz",**saved)
