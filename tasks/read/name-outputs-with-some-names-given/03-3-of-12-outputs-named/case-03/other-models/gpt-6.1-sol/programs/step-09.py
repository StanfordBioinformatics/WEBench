# WHY: Encode the selected weight-only inference as a uniquely maximizing one-to-one score matrix.
import numpy as np
w=np.load('/work/weights.npz')
assignment=np.array([9,10,6,3,8,1,11,7,2,4,5,0])
known=w['known_units'].astype(int)
assert np.array_equal(np.sort(assignment),np.arange(12))
assert np.all(assignment[known>=0]==known[known>=0])
S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),assignment]=1.0
np.savez('/work/answer.npz',S=S)
breeds=["American Bulldog","American Pit Bull Terrier","Beagle","Birman",
        "English Setter","Havanese","Pomeranian","Ragdoll","Saint Bernard",
        "Shiba Inu","Siamese","Wheaten Terrier"]
for u,j in enumerate(assignment):
    print(u,j,breeds[j])
print("Saved",S.shape,S.dtype)
