# WHY: Write the weight-derived score matrix and verify its unique maximum-score matching.
import numpy as np
from scipy.optimize import linear_sum_assignment

D=np.load("/work/assignment_evidence.npz")
T=D["scores"]
unknown=D["unknown"].astype(int)
breeds=D["breeds"].astype(int)
known=np.asarray(W["known_units"],dtype=int)

S=np.full((12,12),-1000.0,dtype=np.float64)
for u,j in enumerate(known):
    if j>=0:
        S[u,j]=1000.0
S[np.ix_(unknown,breeds)]=100.0*T[np.ix_(unknown,breeds)]

rows,cols=linear_sum_assignment(-S)
best=float(S[rows,cols].sum())
alternatives=[]
for u,j in zip(rows,cols):
    Q=S.copy()
    Q[u,j]=-1e6
    r,c=linear_sum_assignment(-Q)
    alternatives.append(float(S[r,c].sum()))
margin=best-max(alternatives)
assert margin>0
assert S.dtype==np.float64 and S.shape==(12,12)
assert np.isfinite(S).all() and np.max(np.abs(S))<=1e6
assert np.all(cols[known>=0]==known[known>=0])
np.savez("/work/answer.npz",S=S)

print("Unit-to-listed-breed assignment:",cols.tolist())
print("Best total score:",best)
print("Margin over second-best matching:",margin)
print("Saved /work/answer.npz")
