# WHY: Compare weight-derived class geometry with an explicitly specified breed-trait graph; scores depend on weights and general breed knowledge only.
import numpy as np, itertools
w=np.load('/work/weights.npz')
# Columns: cat, coat length, curl/roughness, upright ears, muzzle length,
# head breadth, white fraction, warm-coat fraction, dark contrast, body size.
T=np.array([
 [0,.05,0,.15,.15,1.00,.70,.10,.45,.65], # American Bulldog
 [0,.05,0,.30,.40,.90,.25,.30,.55,.55], # Pit Bull
 [0,.10,0,.00,.65,.50,.35,.35,.90,.35], # Beagle
 [1,.75,.15,1,.25,.45,.65,.20,.90,.25], # Birman
 [0,.65,.35,0,.95,.40,.70,.10,.80,.65], # English Setter
 [0,1.0,.75,0,.30,.50,.50,.15,.60,.10], # Havanese
 [0,1.0,.50,1,.30,.65,.10,.80,.25,.05], # Pomeranian
 [1,1.0,.15,1,.30,.60,.70,.10,.55,.40], # Ragdoll
 [0,.65,.20,0,.60,.95,.45,.35,.90,1.0], # Saint Bernard
 [0,.30,.20,1,.55,.65,.25,.65,.40,.30], # Shiba Inu
 [1,.05,0,1,.45,.15,.45,.35,.95,.20], # Siamese
 [0,.90,1.0,0,.65,.60,.15,.80,.10,.50], # Wheaten
])
# Standardize non-species traits so no raw attribute scale dominates.
Z=(T-T.mean(0))/np.maximum(T.std(0),1e-12)
known=w['known_units'].astype(int)
uu=np.flatnonzero(known<0)
jj=np.setdiff1d(np.arange(12),known[known>=0])
perms=np.array(list(itertools.permutations(jj)),dtype=np.int8)
P=np.tile(known,(len(perms),1))
P[:,uu]=perms
def cosine(x):
    return x@x.T/np.maximum(np.linalg.norm(x,axis=1)[:,None]*np.linalg.norm(x,axis=1),1e-12)
F=w['fc2_w']-w['fc2_w'].mean(0)
geometries={'fc2':cosine(F),'head_product':cosine(F@w['fc1_w'])}
variants={
 'balanced':np.array([3,1,1,1,1,1,1,1,1,.25]),
 'color':np.array([3,1,.5,1,.5,.5,2,2,2,.1]),
 'shape':np.array([3,1,.5,2,2,2,.5,.5,.5,.25]),
 'coat':np.array([3,2,2,1,.5,.5,1,1,1,.1]),
}
tentative=np.array([9,10,6,3,8,1,11,7,2,4,5,0])
records=[]
for gn,C in geometries.items():
    for vn,v in variants.items():
        G=cosine(Z*np.sqrt(v))
        score=np.zeros(len(P))
        for u in range(12):
            for r in range(u):
                score+=C[u,r]*G[P[:,u],P[:,r]]
        best=np.argsort(score)[-3:][::-1]
        idx=np.flatnonzero(np.all(P==tentative,1))[0]
        print(gn,vn,"tentative rank",int((score>score[idx]).sum()+1),
              "gap",round(float(score[best[0]]-score[idx]),3))
        for i in best:
            print(round(float(score[i]),3),P[i].tolist())
        records.append(P[best[0]])
np.savez('/work/trait_graph.npz',traits=T,best=np.array(records),tentative=tentative)
