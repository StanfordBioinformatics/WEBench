# WHY: Write the inferred permutation as a uniquely matched score matrix, without altering any weights.
import numpy as np
from scipy.optimize import linear_sum_assignment

assignment=np.array([3,6,2,8,4,5,0,11,7,1,10,9],dtype=int)
names=[
    "Abyssinian","Bengal","Great Pyrenees","Maine Coon",
    "Miniature Pinscher","Newfoundland","Pomeranian","Pug",
    "Samoyed","Scottish Terrier","Shiba Inu","Wheaten Terrier"
]
S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),assignment]=100.0
np.savez("/work/answer.npz",S=S)

r,c=linear_sum_assignment(-S)
assert np.array_equal(c,assignment)
best=S[r,c].sum()
alternatives=[]
for u,j in enumerate(assignment):
    T=S.copy()
    T[u,j]=-1e6
    rr,cc=linear_sum_assignment(-T)
    alternatives.append(S[rr,cc].sum())
print("Selected score:",best,"second-best score:",max(alternatives))
for u,j in enumerate(assignment):
    print(u,"->",j,names[j])

original=np.load("/work/weights_copy.npz")
assert all(np.array_equal(np.asarray(W[k]),original[k]) for k in W)
print("All supplied arrays remain identical.")
