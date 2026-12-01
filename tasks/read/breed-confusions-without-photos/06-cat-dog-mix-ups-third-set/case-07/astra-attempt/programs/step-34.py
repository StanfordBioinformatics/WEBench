# WHY: Record the manually inferred score matrix and check its structural consistency with the public confusion law; no behavioral fitting is performed.
import numpy as np
mapping=np.array([0,6,2,5,3,7,1,4])
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),mapping]=1.
np.savez("/work/answer.npz",S=S)
names=["American Bulldog","American Pit Bull Terrier","Birman","Boxer",
       "Persian","Ragdoll","Siamese","Staffordshire Bull Terrier"]
for j,u in enumerate(mapping):print(f"{j}: {names[j]} -> {u}")
cats={2,4,5,6};dogs={0,1,3,7}
assert all(j==u or ((j in cats)!=(u in cats)) for j,u in enumerate(mapping))
assert len(set(mapping))==8
print("Proposed nontrivial cycles: (1,6), (3,5,7,4).")
print("Unchanged predictions: 0 and 2.")
# Verify that the stored original-weight copy remains identical to W.
original=np.load("/work/weights.npz")
assert all(np.array_equal(original[k],np.asarray(W[k])) for k in original.files)
print("All supplied weights unchanged.")
