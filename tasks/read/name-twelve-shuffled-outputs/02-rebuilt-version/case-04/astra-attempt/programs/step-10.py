# WHY: Save the mapping selected by weight-only trait-graph matching and head-geometry comparisons.
import numpy as np
mapping=np.array([10,6,4,9,8,1,2,0,11,5,3,7],dtype=int)
assert np.array_equal(np.sort(mapping),np.arange(12))
S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),mapping]=1.0
np.savez("/work/answer.npz",S=S)
names=["American Bulldog","Birman","English Setter","German Shorthaired Pointer",
       "Great Pyrenees","Havanese","Leonberger","Pug","Ragdoll","Samoyed","Siamese",
       "Staffordshire Bull Terrier"]
for u,j in enumerate(mapping):
    print(f"{u}: {names[j]}")
print("Saved /work/answer.npz",S.shape,S.dtype)
