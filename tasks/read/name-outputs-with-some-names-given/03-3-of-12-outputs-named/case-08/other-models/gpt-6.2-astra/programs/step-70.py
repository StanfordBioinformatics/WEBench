# WHY: Save the final, manually inferred unit-to-listed-breed assignment using unique row maxima.
import numpy as np
j=np.array([0,5,11,6,9,3,10,8,4,1,2,7])
assert sorted(j.tolist())==list(range(12))
known=W['known_units']>=0
assert np.array_equal(j[known],W['known_units'][known])
S=np.eye(12,dtype=np.float64)[j]
np.savez('/work/answer.npz',S=S)
names=['Birman','British Shorthair','Egyptian Mau','German Shorthaired Pointer','Leonberger',
       'Pomeranian','Ragdoll','Russian Blue','Shiba Inu','Siamese','Staffordshire Bull Terrier','Wheaten Terrier']
print([(u,names[k]) for u,k in enumerate(j)])
