# WHY: Encode the inferred unit-to-breed assignment in the required float64 score matrix and verify its one-to-one matching.
import numpy as np
from scipy.optimize import linear_sum_assignment
names=["Abyssinian","Basset Hound","Bengal","Birman","Boxer",
       "English Cocker Spaniel","Maine Coon","Miniature Pinscher",
       "Newfoundland","Ragdoll","Scottish Terrier","Siamese"]
assignment=np.array([5,9,10,0,7,2,6,1,4,11,3,8])
S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),assignment]=1.0
np.savez("/work/answer.npz",S=S)
rows,cols=linear_sum_assignment(-S)
assert np.array_equal(cols,assignment)
assert S.dtype==np.float64 and np.isfinite(S).all()
for u,j in zip(rows,cols):
    print(f"{u}: {names[j]}")
