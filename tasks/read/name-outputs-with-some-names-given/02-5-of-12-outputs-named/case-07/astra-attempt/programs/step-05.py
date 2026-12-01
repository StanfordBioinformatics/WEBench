# WHY: Write the inferred unit-to-breed assignment as a finite float64 score matrix with a unique maximum matching.
import numpy as np
from scipy.optimize import linear_sum_assignment
mapping=np.array([7,2,4,8,9,10,6,1,5,11,3,0],dtype=int)
known=np.asarray(W["known_units"],dtype=int)
assert np.array_equal(np.sort(mapping),np.arange(12))
assert np.all(mapping[known>=0]==known[known>=0])
S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),mapping]=1.0
r,c=linear_sum_assignment(-S)
assert np.array_equal(c,mapping)
np.savez("/work/answer.npz",S=S)
breeds=["Basset Hound","Birman","Boxer","English Cocker Spaniel",
        "German Shorthaired Pointer","Great Pyrenees","Leonberger",
        "Pug","Ragdoll","Samoyed","Siamese","Staffordshire Bull Terrier"]
for u,j in enumerate(mapping):
    print(u, "->", breeds[j], "(named)" if known[u]>=0 else "(inferred)")
print("File written: /work/answer.npz")
print("Unique matching score: 12; any other permutation scores at most 10.")
