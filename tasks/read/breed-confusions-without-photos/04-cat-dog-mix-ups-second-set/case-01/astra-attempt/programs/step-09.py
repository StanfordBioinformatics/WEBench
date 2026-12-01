# WHY: Compare legal label-mixing mechanisms against weight Gram matrices plus fixed world-knowledge breed attributes.
import numpy as np, itertools
from scipy.optimize import nnls
dogs=[0,1,3,7]; cats=[2,4,5,6]
H=np.eye(8)-np.ones((8,8))/8
# Breed order: Bulldog, Pit Bull, Birman, Boxer, Persian, Ragdoll, Siamese, Staffordshire.
# Fixed qualitative attributes, not measurements from photographs or network behavior.
attributes={
 "cat":          [0,0,1,0,1,1,1,0],
 "long_coat":    [0,0,1,0,1,1,0,0],
 "color_point":  [0,0,1,0,0,1,1,0],
 "light_coat":   [1,.4,.85,.25,.8,.95,.65,.15],
 "warm_coat":    [.2,.4,.35,1,.25,.2,.75,.25],
 "flat_face":    [1,.5,0,1,1,0,0,.5],
}
F=np.array(list(attributes.values()),float).T
F=H@F
F/=np.linalg.norm(F,axis=0,keepdims=True)
mechanisms=[]
for ds in itertools.permutations(dogs):
 for cs in itertools.permutations(cats):
    p=np.empty(8,dtype=int); p[cats]=ds; p[dogs]=cs
    seen=set(); cycles=[]
    for j in range(8):
        if j not in seen:
            cyc=[]; q=j
            while q not in seen:
                seen.add(q);cyc.append(q);q=int(p[q])
            cycles.append(cyc)
    if any(len(c) not in (2,4) for c in cycles): continue
    for high in itertools.product([False,True],repeat=len(cycles)):
        f=np.arange(8)
        for c,hi in zip(cycles,high):
            if hi: f[c]=p[c]
        mechanisms.append((p.copy(),cycles,high,f))
v=H@W["fc2_w"]
mats={"fc2":v,"head":v@W["fc1_w"]}
saved={}
for name,z in mats.items():
    G=z@z.T; G/=np.trace(G)/8
    results=[]
    for p,cycles,high,f in mechanisms:
        for r in [.35,.5,.65,.8]:
            M=np.zeros((8,8))
            for c,hi in zip(cycles,high):
                for j in c:
                    M[j,j]=r if hi else 1
                    M[p[j],j]=1 if hi else r
            T=H@M
            B=[T@T.T]
            U=T@F
            B += [np.outer(U[:,k],U[:,k]) for k in range(F.shape[1])]
            B += [H]
            design=np.array(B).reshape(len(B),-1).T
            coef,error=nnls(design,G.ravel())
            results.append((float(error**2),f.tolist(),cycles,high,r,coef.tolist()))
    results.sort(key=lambda x:x[0])
    saved[name]=results
    print(name, "best distinct dominant maps:")
    found=set()
    for row in results:
        key=tuple(row[1])
        if key in found: continue
        found.add(key);print(row)
        if len(found)==12: break
np.save("/work/semantic_weight_fits.npy",saved,allow_pickle=True)
print("Attribute coefficient order: isotropic,",list(attributes),"head noise")
print("Mechanisms:",len(mechanisms))
