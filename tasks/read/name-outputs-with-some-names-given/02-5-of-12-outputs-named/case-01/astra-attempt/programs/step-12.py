# WHY: Encode the inferred one-to-one mapping as a finite float64 score matrix with a unique optimum.
import numpy as np
from scipy.optimize import linear_sum_assignment

mapping=np.array([3,9,2,5,0,11,7,10,1,4,6,8],dtype=int)
known=np.asarray(W["known_units"],dtype=int)
assert np.array_equal(np.sort(mapping),np.arange(12))
assert np.all(mapping[known>=0]==known[known>=0])

S=np.zeros((12,12),dtype=np.float64)
S[np.arange(12),mapping]=1.0
np.savez("/work/answer.npz",S=S)

r,c=linear_sum_assignment(-S)
assert np.array_equal(c,mapping)
best=S[r,c].sum()
alternatives=[]
for u,j in enumerate(mapping):
    T=S.copy()
    T[u,j]=-1000.0
    rr,cc=linear_sum_assignment(-T)
    alternatives.append(S[rr,cc].sum())
assert max(alternatives)<best

names=["Abyssinian","American Pit Bull Terrier","Beagle","Bengal","Birman",
       "German Shorthaired Pointer","Leonberger","Maine Coon","Ragdoll",
       "Saint Bernard","Siamese","Staffordshire Bull Terrier"]
for u,j in enumerate(mapping):
    print(u, "->", names[j])
print("Score-matrix optimum:",best,"runner-up:",max(alternatives))
print("Saved /work/answer.npz; no network evaluations were used.")
