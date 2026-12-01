# WHY: Rank the permitted hidden cycle structures by weight-only head affinities.
import numpy as np, itertools
from scipy.optimize import linear_sum_assignment
A=np.asarray(W['fc2_w']); B=A@np.asarray(W['fc1_w'])
def cos(X):
    X=X-X.mean(0,keepdims=True)
    return X@X.T/np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1))
C=cos(B)
cats=[2,4,5,6]; dogs=[0,1,3,7]
schemes=[]
for dp in itertools.permutations(dogs):
    for cp in itertools.permutations(cats):
        p=np.arange(8)
        p[cats]=dp; p[dogs]=cp
        seen=set(); cycles=[]
        for j in range(8):
            if j not in seen:
                cyc=[]; k=j
                while k not in seen:
                    cyc.append(k); seen.add(k); k=int(p[k])
                cycles.append(cyc)
        if any(len(c) not in [2,4] for c in cycles): continue
        score=sum(C[j,p[j]] for j in range(8))
        schemes.append((score,tuple(p),cycles))
schemes.sort(reverse=True,key=lambda x:x[0])
print("Centered composed-head cosine:\n",np.round(C,3))
for score,p,cycles in schemes[:24]:
    print(round(score,4),p,cycles)
# Fix every cycle-consistent answer candidate before any EXECUTE measurements.
maps=set()
for _,p,cycles in schemes:
    for active in itertools.product([False,True],repeat=len(cycles)):
        m=list(range(8))
        for use,cyc in zip(active,cycles):
            if use:
                for j in cyc:m[j]=p[j]
        maps.add(tuple(m))
maps=np.array(sorted(maps),dtype=np.int64)
np.save('/work/fixed_map_candidates.npy',maps)
print("Fixed admissible map candidates:",len(maps))
print("head singular values:",np.round(np.linalg.svd(B-B.mean(0),compute_uv=False),4))
