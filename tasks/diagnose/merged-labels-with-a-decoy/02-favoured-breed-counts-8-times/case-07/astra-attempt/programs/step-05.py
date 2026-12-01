# WHY: Record the inferred class-to-label mapping and summarize the cross-layer weight alignment; no network execution is performed.
import numpy as np
D=np.load("/work/head.npz")
F,U=D["F"],D["U"]
X=np.column_stack([np.ones(128),F.T])
penalty=np.diag([0.]+[0.05]*12)
B=np.linalg.solve(X.T@X+penalty,X.T@U)[1:]
print("Per-class cross-layer coefficients: mean, median, fraction positive")
for c in range(12):
    print(c, np.round(B[c].mean(),5), np.round(np.median(B[c]),5), np.round((B[c]>0).mean(),3))
labels=np.arange(12)
labels[[1,2,7,8]]=2
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
np.savez("/work/answer.npz",M=M)
print("Training labels by original class:",labels.tolist())
print("Saved /work/answer.npz")
