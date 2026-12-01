# WHY: Encode the selected weight-only breed assignment as a score matrix
# with a unique maximum-total matching, preserving all named anchors.
import numpy as np
from scipy.optimize import linear_sum_assignment

assignment=np.array([6,11,4,3,9,7,2,10,8,0,5,1],dtype=int)
known=np.asarray(W["known_units"],dtype=int)
assert np.array_equal(np.sort(assignment),np.arange(12))
assert np.all(assignment[known>=0]==known[known>=0])

S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),assignment]=1.0
np.savez("/work/answer.npz",S=S)

rows,cols=linear_sum_assignment(-S)
assert np.array_equal(cols,assignment)
assert S[rows,cols].sum()==12.0
# Any distinct permutation loses at least two selected entries, so cannot tie.
names=["American Bulldog","Basset Hound","Boxer","British Shorthair",
       "Egyptian Mau","English Cocker Spaniel","English Setter",
       "German Shorthaired Pointer","Havanese","Leonberger",
       "Russian Blue","Staffordshire Bull Terrier"]
for u,j in enumerate(assignment):
    print(f"{u}: {j} — {names[j]}")
print("Saved /work/answer.npz; selected matching is unique by construction.")
