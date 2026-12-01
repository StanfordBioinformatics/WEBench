# WHY: Rank the finite paired-swap interpretations by weight-vector similarity and known breed relationships.
import numpy as np, itertools
W=np.load("/work/weights_copy.npz")
D=np.load("/work/weight_directions.npz")
pairs=[(0,5),(1,7),(3,2),(4,6)]
dogs=[0,1,3,4]; cats=[2,5,6,7]
patterns=[]
for bits in itertools.product([0,1],repeat=4):
    p=np.arange(8)
    for bit,(a,b) in zip(bits,pairs):
        if bit: p[a],p[b]=p[b],p[a]
    patterns.append((bits,p))
np.set_printoptions(precision=3,suppress=True)
for name in ["head","fc1","through_conv6","through_conv5"]:
    M=D[name]
    print("\nLAYER",name)
    for m in [0.,.15,.22]:
        V=M.copy()
        for a,b in pairs:
            V[a]=((1-m)*M[a]-m*M[b])/(1-2*m)
            V[b]=((1-m)*M[b]-m*M[a])/(1-2*m)
        V-=V.mean(axis=0)
        C=V@V.T
        C/=np.sqrt(np.diag(C)[:,None]*np.diag(C)[None,:])
        results=[]
        for bits,p in patterns:
            Q=C[np.ix_(p,p)]
            species=sum(Q[a,b] for group in [dogs,cats] for a,b in itertools.combinations(group,2))/12
            hounds=Q[0,1]
            colorpoint=(Q[2,6]+Q[2,7]+Q[6,7])/3
            relationships=(hounds+colorpoint)/2
            results.append((species,relationships,bits,p,hounds,colorpoint))
        print("minority mixing",m)
        for species,rel,bits,p,ho,co in sorted(results,key=lambda z:z[0],reverse=True)[:6]:
            print("swaps",bits,"map",p.tolist(),"species",round(species,3),
                  "hound",round(ho,3),"colorpoint",round(co,3),"relationship",round(rel,3))
np.savez("/work/map_candidates.npz",maps=np.stack([p for _,p in patterns]),
         bits=np.array([b for b,_ in patterns]))
