# WHY: Compare weight-derived class directions; no inputs or network activations are computed.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=160)
F=np.asarray(W["fc2_w"])
H=np.asarray(W["fc1_w"])
def cosine(A):
    A=A-A.mean(axis=0,keepdims=True)
    return A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1))
print("Centered fc2 row cosines:\n",cosine(F))
print("Centered fc2@fc1 row cosines:\n",cosine(F@H))
print("Head row positive/negative mass:")
print(np.c_[np.maximum(F,0).sum(1), np.minimum(F,0).sum(1)])
# Enumerate the public-law mapping possibilities before using any EXECUTE evidence.
import itertools
def quad_maps(q):
    ans=set()
    for p in itertools.permutations(q):
        s=dict(zip(q,p))
        if any(s[x]==x for x in q): continue
        seen=set(); cycles=[]
        for x in q:
            if x in seen: continue
            c=[]; y=x
            while y not in seen:
                seen.add(y); c.append(y); y=s[y]
            cycles.append(c)
        if sorted(map(len,cycles)) not in ([2,2],[4]): continue
        for bits in itertools.product([0,1],repeat=len(cycles)):
            m={x:x for x in q}
            for c,b in zip(cycles,bits):
                if b:
                    for x in c: m[x]=s[x]
            ans.add(tuple(m[x] for x in q))
    return sorted(ans)
cats=[0,3,5,6]; dogs=[1,2,4,7]
C,D=quad_maps(cats),quad_maps(dogs)
maps=[]
for c in C:
    for d in D:
        a=np.arange(8)
        a[cats]=c; a[dogs]=d; maps.append(a)
np.save("/work/law_mappings.npy",np.array(maps))
print("Public-law mappings enumerated:",len(maps),"(actual behavior may differ)")
