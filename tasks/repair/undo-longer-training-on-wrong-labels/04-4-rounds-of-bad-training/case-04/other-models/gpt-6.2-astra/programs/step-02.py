# WHY: Inspect weight statistics and label-structured geometry in the damaged head.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=200)
for k in W:
    x=W[k]
    print(k,x.shape,x.min(),x.max(),x.mean(),x.std())
A=W['fc1_w']; a=W['fc1_b']; B=W['fc2_w']; b=W['fc2_b']
print("B row quantiles, means, stds, biases")
print(np.column_stack([np.quantile(B,[0,.1,.25,.5,.75,.9,1],axis=1).T,B.mean(1),B.std(1),b]))
print("B row correlations")
print(np.corrcoef(B))
print("Quantiles of B col means/stds, A row means/stds/biases, A col means/stds")
for d in [B.mean(0),B.std(0),A.mean(1),A.std(1),a,A.mean(0),A.std(0)]:
    print(np.quantile(d,[0,.1,.25,.5,.75,.9,1]))
print("A leading singular values")
print(np.linalg.svd(A,compute_uv=False)[:40])
