# WHY: Compare all remaining three-unit group partitions using weight-row
# cosine similarities alone. This does not use classifier behavior.
import numpy as np,itertools
np.set_printoptions(precision=4,suppress=True)
V=W["fc2_w"]-W["fc2_w"].mean(0)
def cosine(a):
    a=a-a.mean(0)
    return a@a.T/np.outer(np.linalg.norm(a,axis=1),np.linalg.norm(a,axis=1))
rest={0,1,3,7,9,10,11}
for name,G in [("fc2",cosine(V)),("fc2_fc1",cosine(V@W["fc1_w"]))]:
    rows=[]
    for p in sorted(rest):
        r=sorted(rest-{p})
        for t in itertools.combinations(r,3):
            other=tuple(sorted(set(r)-set(t)))
            if t>other: continue
            groups=[(2,4,8),(5,6,p),t,other]
            value=sum(G[a,b] for g in groups for a,b in itertools.combinations(g,2))
            rows.append((value,groups))
    rows.sort(reverse=True)
    print(name,"best partitions, with the two dog groups interchangeable")
    for value,groups in rows[:8]: print(round(value,5),groups)
