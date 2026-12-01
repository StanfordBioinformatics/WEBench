# WHY: Analyze head weight coordinates, common suppression, and cross-layer alignment; no inputs or activations are computed.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
F = np.asarray(W["fc1_w"]); b = np.asarray(W["fc1_b"])
B = np.asarray(W["fc2_w"]); c = np.asarray(W["fc2_b"])
lost=np.array([0,1,2,3,4,5,6,7,11]); kept=np.array([8,9,10])
groups=[[0,3,5,8],[6,7,11,9],[1,2,4,10]]
m=B[lost].mean(0)
ix=np.argsort(m)
print("Columns ordered by removed-row mean. Columns: index, mean lost, mean kept, fc1 norm, fc1 row sum, fc1 bias, fc2 weights")
for j in ix:
    print(j, np.round([m[j],B[kept,j].mean(),np.linalg.norm(F[j]),F[j].sum(),b[j]],3), np.round(B[:,j],3))
print("fc1 row-norm quantiles:",np.quantile(np.linalg.norm(F,axis=1),np.arange(0,1.01,.1)))
print("fc1 row-sum quantiles:",np.quantile(F.sum(1),np.arange(0,1.01,.1)))
print("fc2 bias mean lost/kept",c[lost].mean(),c[kept].mean())
print("fc2 row min/max, positive fraction:")
for j in range(12):
    print(j,B[j].min(),B[j].max(),(B[j]>0).mean())
print("Correlation of fc1 row norm/sum/bias and lost/kept fc2 mean:")
print(np.corrcoef(np.array([np.linalg.norm(F,axis=1),F.sum(1),b,m,B[kept].mean(0)])))
C=B.copy(); C[lost]-=m
print("Removed-mean-centered fc2 Gram:\n", C@C.T)
print("Linear head product row norms:",np.linalg.norm(C@F,axis=1))
print("Singular values fc2 centered among lost:", np.linalg.svd(C[lost],compute_uv=False))
print("Group means (lost rows) norms:",[np.linalg.norm(B[g[:3]].mean(0)) for g in groups])
print("fc1 output mean coordinate norm:",np.linalg.norm(F.mean(0)))
