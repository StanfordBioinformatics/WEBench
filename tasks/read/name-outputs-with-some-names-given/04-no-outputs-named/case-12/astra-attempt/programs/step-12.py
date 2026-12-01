# WHY: Write the final, unique score-matrix assignment inferred from the
# weight analyses. No source weights are changed.
import numpy as np
from scipy.optimize import linear_sum_assignment

assignment=np.array([5,1,10,9,7,2,8,4,0,11,3,6])
names=["Birman","German Shorthaired Pointer","Great Pyrenees","Leonberger",
       "Miniature Pinscher","Newfoundland","Pug","Ragdoll","Samoyed",
       "Scottish Terrier","Siamese","Staffordshire Bull Terrier"]
S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),assignment]=1000.0
assert sorted(assignment.tolist())==list(range(12))
assert np.isfinite(S).all() and np.max(np.abs(S))<=1e6
np.savez("/work/answer.npz",S=S)

r,c=linear_sum_assignment(-S)
best=S[r,c].sum()
alternatives=[]
for u,j in enumerate(assignment):
    T=S.copy()
    T[u,j]=-1e6
    rr,cc=linear_sum_assignment(-T)
    alternatives.append(S[rr,cc].sum())
print("Score-matrix optimum:",best)
print("Gap to best distinct matching:",best-max(alternatives))
for u,j in enumerate(assignment):
    print(u,names[j])
