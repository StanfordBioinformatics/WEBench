# WHY: Rank permitted cycle structures using similarities among weight-derived head directions only.
import numpy as np, itertools
np.set_printoptions(precision=3,suppress=True,linewidth=160)
W=np.load("/work/source_weights.npz")
A=W["fc2_w"]-W["fc2_w"].mean(0)
def cosine(z):
    return z@z.T/np.outer(np.linalg.norm(z,axis=1),np.linalg.norm(z,axis=1))
features={"head":A,"head_fc1":A@W["fc1_w"]}
for p in [0,1,2]:
    z=np.maximum(A,0)**(p+1)
    print("positive head power",p+1,"\n",cosine(z))
for count in [2,3,4]:
    inds=np.argsort(A,axis=0)[-count:,:]
    top=np.zeros_like(A)
    for j in range(128):top[inds[:,j],j]=1
    print("top",count,"co-occurrence\n",top@top.T)
cats=[0,1,3,5];dogs=[2,4,6,7]
schemes=[]
for cd in itertools.permutations(dogs):
    for dc in itertools.permutations(cats):
        s=np.arange(8)
        s[cats]=cd;s[dogs]=dc
        cycles=[]; seen=set()
        for j in range(8):
            if j in seen:continue
            cyc=[];q=j
            while q not in seen:
                seen.add(q);cyc.append(q);q=int(s[q])
            cycles.append(cyc)
        if any(len(c)>4 for c in cycles):continue
        schemes.append((s,cycles))
print("permitted distinct schemes",len(schemes))
for name,z in features.items():
    c=cosine(z)
    ranked=[]
    for s,cycles in schemes:
        score=sum(c[j,s[j]] for j in range(8))
        ranked.append((score,s.tolist(),cycles))
    ranked.sort(reverse=True,key=lambda x:x[0])
    print(name,"top cycle schemes")
    for r in ranked[:12]:print(r)
