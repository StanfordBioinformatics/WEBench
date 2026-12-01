# WHY: Analyze head-weight correlations and class-group structure, without evaluating any input.
import numpy as np
z=np.load("/work/weights.npz")
A=z["fc1_w"]; b=z["fc1_b"]; B=z["fc2_w"]; d=z["fc2_b"]
m=A.mean(1); C=A-m[:,None]
groups=[[0,1,3,6],[2,7,8,10],[4,5,9,11]]
G=np.array([B[g].mean(0) for g in groups])
T=B.copy()
for g in groups:
    T[g]-=B[g].mean(0)
print("fc2 row correlations\n",np.round(np.corrcoef(B),3))
print("fc2 centered output-column singular values",np.linalg.svd(B-B.mean(0),compute_uv=False))
print("fc2 group means: row-mean, row-std",G.mean(1),G.std(1))
print("fc2 within-group norms",np.linalg.norm(T,axis=1))
print("fc2 column mean quantiles",np.quantile(B.mean(0),[0,.05,.25,.5,.75,.95,1]))
Q=np.column_stack([m,b,C.std(1),B.mean(0),B.std(0),G.std(0),T.std(0)])
print("Correlations: fc1 rowmean, bias, centered std; fc2 colmean, colstd, group std, within std")
print(np.round(np.corrcoef(Q.T),3))
print("unit, fc1 mean/bias/std, fc2 colmean/std, group std/within std")
for i in np.argsort(m):
    print(i, *[round(v,5) for v in Q[i]])
print("fc1 column-mean quantiles",np.quantile(A.mean(0),[0,.05,.25,.5,.75,.95,1]))
print("fc1 centered column-mean norm",np.linalg.norm(C.mean(0)))
print("fc1 mean alignments with left singular vectors")
u,s,v=np.linalg.svd(C,full_matrices=False)
print(np.round((u.T@m)[:24],5))
print("fc2 common output vector components in hidden mean")
print("B row sums weighted by fc1 means", B@m)
