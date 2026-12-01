# WHY: Rank structurally compatible maps using only weight similarities and stated breed-morphology relationships.
import numpy as np,itertools
W=dict(np.load("/work/weights_copy.npz"))
np.set_printoptions(precision=4,suppress=True,linewidth=160)
A=W["fc2_w"]-W["fc2_w"].mean(0)
B=A@W["fc1_w"]
C=B@W["conv6_w"].sum((2,3))
D=C@W["conv5_w"].sum((2,3))
rep={"fc2":A,"fc1_product":B,"conv6_product":C,"conv5_product":D}
grams={}
for name,V in rep.items():
    V=V/np.linalg.norm(V,axis=1,keepdims=True)
    grams[name]=V@V.T
# Similar coat/form families from breed descriptions, not supplied or generated examples:
# Basset-Beagle; Birman-Siamese (pointed coats); Persian-Ragdoll (often pale/long coat);
# Cocker-Setter (long-coated sporting dogs).
morph_pairs=[(0,1),(2,7),(5,6),(3,4)]
dogs={0,1,3,4};cats={2,5,6,7}
maps=[]
for dog_units in [{1,3,6,7},{0,2,4,5}]:
    high_dogs=sorted(dogs-dog_units)
    high_cats=sorted(cats & dog_units)
    for catdest in itertools.permutations(high_cats):
        for dogdest in itertools.permutations(high_dogs):
            f=np.arange(8)
            for j,u in zip(high_dogs,catdest): f[j]=u
            for j,u in zip(high_cats,dogdest): f[j]=u
            scores={n:np.array([G[f[j],f[k]] for j,k in morph_pairs]) for n,G in grams.items()}
            total=sum(v.sum() for v in scores.values())/len(scores)
            maps.append((total,tuple(f),scores))
for total,f,scores in sorted(maps,key=lambda x:x[0],reverse=True):
    print("\nmap",f,"mean summed morphology alignment",round(total,4))
    for n,v in scores.items(): print(n,v,"sum",round(float(v.sum()),4))
np.savez("/work/map_comparison.npz",
         maps=np.array([m[1] for m in maps]),
         scores=np.array([m[0] for m in maps]))
