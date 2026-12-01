# WHY: Encode the weight-derived assignment as a finite float64 score matrix with a unique maximum matching.
import numpy as np
from scipy.optimize import linear_sum_assignment

assignment=np.array([0,5,11,6,9,3,4,8,10,1,2,7],dtype=int)
names=["Birman","British Shorthair","Egyptian Mau","German Shorthaired Pointer",
       "Leonberger","Pomeranian","Ragdoll","Russian Blue","Shiba Inu",
       "Siamese","Staffordshire Bull Terrier","Wheaten Terrier"]
assert np.array_equal(np.sort(assignment),np.arange(12))
known=np.asarray(W["known_units"],dtype=int)
assert np.all(assignment[known>=0]==known[known>=0])
S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),assignment]=100.0
np.savez("/work/answer.npz",S=S)
rows,cols=linear_sum_assignment(-S)
assert np.array_equal(cols,assignment)
# Any different permutation loses at least two selected entries, hence at least 200 score.
print("Saved /work/answer.npz; shape",S.shape,"dtype",S.dtype,"matching score",S[rows,cols].sum())
for u,j in enumerate(assignment):
    print(f"{u}: {names[j]}")
