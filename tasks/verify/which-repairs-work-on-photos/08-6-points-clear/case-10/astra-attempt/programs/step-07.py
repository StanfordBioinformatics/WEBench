# WHY: Confirm candidate7's weight-row mixing and save the weight-based verdict vector.
import numpy as np
z=np.load("/work/heads.npz")
B=z["B"]
scales=np.ones(12)
scales[[3,4,8,9]]=1.25
base=B+scales[:,None]*(z["B4"]-B)
T=np.eye(12)
for a,b in [(1,8),(4,9),(5,7)]:
    T[a,a]=T[b,b]=1-0.13125
    T[a,b]=T[b,a]=0.13125
print("Candidate7 proposed row-mixing residual:",np.linalg.norm(z["B7"]-T@base))
accept=np.array([1,1,0,1,1,0,0,1,0,0],dtype=np.float64)
np.savez("/work/answer.npz",accept=accept)
print("Saved:",accept)
