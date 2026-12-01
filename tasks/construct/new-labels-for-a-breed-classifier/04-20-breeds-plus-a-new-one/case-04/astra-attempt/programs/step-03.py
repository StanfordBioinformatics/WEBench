# WHY: Compare explicitly designed breed-row combinations through their weight geometry only.
import numpy as np
Z=np.load("/work/supplied_weights.npz")
F=Z["fc2_w"]; b=Z["fc2_b"]; C=F-F.mean(axis=0)
names=["Aby","Bengal","Birman","Bombay","Maine","Persian","Ragdoll","RusBlue",
       "Bulldog","PitBull","Beagle","Cocker","Setter","Pointer","Pyrenees",
       "Havanese","Chin","Pinscher","Pug","Samoyed"]
U,s,V=np.linalg.svd(C,full_matrices=False)
print("Breed coordinates in first six weight PCs")
for i,n in enumerate(names):
    print(n,np.round(U[i,:6]*s[:6],3))
designs={
 "coat_and_mask": {19:1.,4:.7,6:-.7,18:.3,8:-.3},
 "coat_mask_less_white": {19:1.,4:.6,6:-.6,18:.25,8:-.25,15:.2,14:-.2},
 "spitz_shaggy_blend": {19:.8,15:.4,4:.45,18:.25,14:-.5,6:-.25,8:-.15},
}
cn=np.linalg.norm(C,axis=1)
species=C[8:].mean(axis=0)-C[:8].mean(axis=0)
species/=np.linalg.norm(species)
for key,d in designs.items():
    a=np.zeros(20)
    for i,v in d.items(): a[i]=v
    q=a@C
    cosine=C@q/(cn*np.linalg.norm(q))
    # Pure Gram products: these are comparisons of supplied parameter rows,
    # not hidden activations, synthetic examples, or network predictions.
    overlap=C@q/(cn**2)
    print("\n",key,"coefficient sum",a.sum(),"centered norm",np.linalg.norm(q),
          "bias",a@b,"species projection",q@species)
    print("PCs",np.round(q@V[:10].T,3))
    print("cosines",[(names[i],round(cosine[i],3)) for i in np.argsort(-cosine)])
    print("relative row overlaps",[(names[i],round(overlap[i],3)) for i in np.argsort(-overlap)[:8]])
print("\nContrast norms and species projection")
for i,j in [(4,6),(18,8),(15,14),(19,14),(7,3)]:
    d=C[i]-C[j]
    print(names[i],"-",names[j],"norm",round(np.linalg.norm(d),3),
          "species",round(d@species,3),"PCs",np.round(d@V[:6].T,3))
