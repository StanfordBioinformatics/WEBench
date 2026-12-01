# WHY: Compare anchored within-group weight similarities and incorporate the supplied breed groups into trait alignment.
import numpy as np,itertools
z=np.load("/work/trait_alignment.npz")
P=z["permutations"];T=z["traits"]
metrics=np.load("/work/geometry_metrics.npz")
ii,jj=np.triu_indices(12,1)
groups=np.array([0,2,2,1,0,0,3,1,2,3,1,3])
within=(groups[P[:,ii]]==groups[P[:,jj]]).astype(float)
H=-(T[:,None,:]-T[None,:,:])**2
Hp=H[P[:,ii],P[:,jj],:]
base=np.array([1.5,1.2,1.0,.6,.8,.25,2,2,2,1,1,1.2,1.2,.6])
names=["Bulldog","PitBull","Beagle","Birman","Setter","Havanese","Pom","Ragdoll","Saint","Shiba","Siamese","Wheaten"]
out={}
for key in ["head_cos","head_fc1","head_arc_False","lift6","lift5"]:
    G=metrics[key]
    trait=np.einsum("pkd,k,d->p",Hp,G[ii,jj],base,optimize=True)
    group=within@G[ii,jj]
    print("\n",key)
    for weight in [0.,.5,1.,2.,4.]:
        value=trait+weight*group
        ix=np.argmax(value)
        print("group weight",weight,":",[names[j] for j in P[ix]])
    out[key+"_trait"]=trait;out[key+"_group"]=group
    # Distinct group partitions; identity within a group does not affect this score.
    bypartition={}
    for ix,p in enumerate(P):
        signature=tuple(groups[p])
        bypartition.setdefault(signature,float(group[ix]))
    best=sorted(bypartition.items(),key=lambda t:t[1],reverse=True)[:3]
    print("Top partitions (groups 0=white dogs,1=cats,2=patterned dogs,3=warm dogs):")
    for signature,value in best:
        print(round(value,3),[list(np.where(np.array(signature)==g)[0]) for g in range(4)])
np.savez("/work/group_alignment.npz",**out)
