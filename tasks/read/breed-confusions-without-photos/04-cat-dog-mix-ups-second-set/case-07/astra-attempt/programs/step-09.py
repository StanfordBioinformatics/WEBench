# WHY: Test planted-cycle structures against output-weight geometry, not against network behavior.
import numpy as np,itertools
w=np.load("/work/weights_copy.npz")
A=w["fc2_w"]-w["fc2_w"].mean(0)
np.set_printoptions(precision=3,suppress=True,linewidth=180)
counts=np.zeros((8,8)); strength=np.zeros((8,8))
for v in A.T:
    ix=np.argsort(v)[-2:]
    i,j=ix
    counts[i,j]+=1;counts[j,i]+=1
    s=max(0,min(v[i],v[j]))
    strength[i,j]+=s;strength[j,i]+=s
print("top-two counts\n",counts)
print("top-two strength\n",strength)
cats=[0,3,5,6]; dogs=[1,2,4,7]
# Enumerate species-alternating permutations with cycles of length 2 or 4,
# which can be allocated to two groups of two cats and two dogs.
records=[]
for cd in itertools.permutations(dogs):
 for dc in itertools.permutations(cats):
    p=np.empty(8,dtype=int)
    p[cats]=cd;p[dogs]=dc
    seen=set();cycles=[]
    for i in range(8):
        if i in seen:continue
        cyc=[];k=i
        while k not in seen:
            seen.add(k);cyc.append(k);k=int(p[k])
        cycles.append(cyc)
    lengths=sorted(map(len,cycles))
    if lengths not in [[2,2,2,2],[2,2,4],[4,4]]:continue
    edges=sorted(set(tuple(sorted((i,int(p[i])))) for i in range(8)))
    score=sum(strength[i,j] for i,j in edges)/np.sqrt(len(edges))
    records.append((score,cycles,p.tolist(),edges))
for r in sorted(records,reverse=True)[:12]:print(r[:3])
print("cross-species similarities, uncentered head and fc1 product")
for name,B in [("fc2",w["fc2_w"]),("fc1",A@w["fc1_w"])]:
    C=B@B.T
    C/=np.sqrt(np.outer(np.diag(C),np.diag(C)))
    print(name,C[np.ix_(cats,dogs)])
