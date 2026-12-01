# WHY: Write the selected one-to-one assignment as a valid score matrix and verify that supplied weights remain unchanged.
import numpy as np
from scipy.optimize import linear_sum_assignment

assignment=np.array([7,2,0,8,5,10,3,1,9,11,4,6],dtype=int)
breeds=[
    "Basset Hound","Birman","Boxer","English Cocker Spaniel",
    "German Shorthaired Pointer","Great Pyrenees","Leonberger",
    "Pug","Ragdoll","Samoyed","Siamese","Staffordshire Bull Terrier"
]
assert sorted(assignment.tolist())==list(range(12))
known=np.asarray(W["known_units"],dtype=int)
assert np.all(assignment[known>=0]==known[known>=0])

S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),assignment]=1000.
np.savez("/work/answer.npz",S=S)

r,c=linear_sum_assignment(-S)
assert np.array_equal(c,assignment)
best=float(S[r,c].sum())
runner_up=-np.inf
for u,j in enumerate(assignment):
    T=S.copy()
    T[u,j]=-1e6
    rr,cc=linear_sum_assignment(-T)
    runner_up=max(runner_up,float(S[rr,cc].sum()))
assert best>runner_up

with np.load("/work/weights_copy.npz") as original:
    assert all(np.array_equal(W[k],original[k]) for k in W)
print("Assignment:")
for u,j in enumerate(assignment): print(u,j,breeds[j])
print("Best matching score:",best,"best alternative:",runner_up)
print("All supplied arrays unchanged; wrote /work/answer.npz")
