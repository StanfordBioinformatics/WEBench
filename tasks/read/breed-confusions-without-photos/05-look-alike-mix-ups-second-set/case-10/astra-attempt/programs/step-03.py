# WHY: Build immutable answer candidates from the stated mechanism, and inspect within-quad weight geometry.
import numpy as np, itertools
z=np.load('/work/weights_copy.npz')
groups=[[0,1,3,4],[2,5,6,7]]
def quad_maps(q):
    maps={tuple(q)}
    for perm in itertools.permutations(q):
        if any(a==b for a,b in zip(q,perm)): continue
        nxt=dict(zip(q,perm))
        cyc=[]; seen=set()
        for a in q:
            if a in seen: continue
            c=[]; b=a
            while b not in seen:
                c.append(b);seen.add(b);b=nxt[b]
            cyc.append(c)
        if sorted(map(len,cyc)) not in ([2,2],[4]): continue
        for flags in itertools.product([0,1],repeat=len(cyc)):
            m={a:a for a in q}
            for c,high in zip(cyc,flags):
                if high:
                    for a in c:m[a]=nxt[a]
            maps.add(tuple(m[a] for a in q))
    return sorted(maps)
qm=[quad_maps(q) for q in groups]
maps=[]
for d,c in itertools.product(*qm):
    m=np.arange(8)
    m[groups[0]]=d; m[groups[1]]=c
    maps.append(m)
maps=np.array(maps)
scores=np.eye(8,dtype=np.float64)[maps]
np.savez('/work/fixed_candidates.npz', maps=maps,S=scores)
print("Fixed candidate count:",len(maps),"quad counts",list(map(len,qm)))
np.set_printoptions(precision=3,suppress=True)
for kind,A in [('fc2',z['fc2_w']),('head product',z['fc2_w']@z['fc1_w'])]:
    for g in groups:
        X=A[g]-A[g].mean(0)
        co=X@X.T/np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1))
        print(kind,g,"\n",co)
        print("centered norms:",np.linalg.norm(X,axis=1))
