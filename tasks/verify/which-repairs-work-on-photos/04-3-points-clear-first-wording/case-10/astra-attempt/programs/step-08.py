# WHY: Confirm candidate 7's row mixing from weights, then save the inferred verdicts in the required format.
import numpy as np
Z=np.load("/work/heads.npz")
A,B,D1,D2=[Z[k] for k in ("A","B","D1","D2")]
P=B[:,:128]-B[:,:128].mean(axis=1,keepdims=True)
Q=(B+D2[7])[:,:128]
Q=Q-Q.mean(axis=1,keepdims=True)
for a,b in [(0,7),(1,4),(3,9)]:
    direction=P[b]-P[a]
    t=(Q[a]-P[a])@direction/(direction@direction)
    residual=np.linalg.norm(Q[a]-((1-t)*P[a]+t*P[b]))
    print("Candidate 7 pair",a,b,"mixing",t,"residual",residual)
accept=np.array([1,1,1,1,0,0,0,0,0,1],dtype=np.float64)
np.savez("/work/answer.npz",accept=accept)
print("Saved accept:",accept)
