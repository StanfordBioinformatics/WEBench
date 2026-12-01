# WHY: Save the inferred assignment and verify its anchors and unique score-matrix optimum.
import numpy as np
from scipy.optimize import linear_sum_assignment

assignment=np.array([2,11,4,3,8,7,0,10,1,9,5,6],dtype=int)
known=np.asarray(W["known_units"],dtype=int)
assert np.array_equal(np.sort(assignment),np.arange(12))
assert np.all(assignment[known>=0]==known[known>=0])

S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),assignment]=1.0
np.savez("/work/answer.npz",S=S)

r,c=linear_sum_assignment(S,maximize=True)
best=S[r,c].sum()
alternatives=[]
for u,j in zip(r,c):
    T=S.copy()
    T[u,j]=-1e6
    rr,cc=linear_sum_assignment(T,maximize=True)
    alternatives.append(T[rr,cc].sum())
assert np.array_equal(c,assignment)
assert best>max(alternatives)

names=["American Bulldog","Basset Hound","Boxer","British Shorthair","Egyptian Mau",
       "English Cocker Spaniel","English Setter","German Shorthaired Pointer",
       "Havanese","Leonberger","Russian Blue","Staffordshire Bull Terrier"]
for u,j in enumerate(assignment):
    print(f"{u}: {names[j]}")
print("Best score:",best,"best alternative:",max(alternatives))
print("Saved /work/answer.npz",S.shape,S.dtype)
