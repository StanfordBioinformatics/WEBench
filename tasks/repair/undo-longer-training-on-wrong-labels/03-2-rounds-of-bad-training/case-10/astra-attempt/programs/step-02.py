# WHY: Measure head-weight correlations and per-unit structure without evaluating any network.
import numpy as np
z=np.load("/work/source_weights.npz")
A=z["fc1_w"]; b=z["fc1_b"]; B=z["fc2_w"]; c=z["fc2_b"]
S=[0,4,5,6,7,11]; T=[1,9]; N=[2,3,8,10]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("B row correlations\n",np.corrcoef(B))
print("fc1 row sum vs output column statistics")
features=np.stack([A.mean(1),np.linalg.norm(A,axis=1),b,B.mean(0),B[S].mean(0),
                   B[N].mean(0),B[T].mean(0),B.std(0)])
print(np.corrcoef(features))
print("index Amean Anorm b then B rows [0..11]")
for i in np.argsort(A.mean(1)):
    print(i, np.round([A[i].mean(),np.linalg.norm(A[i]),b[i]],4), np.round(B[:,i],4))
print("column mean by fc1 row mean quartile, B row averages")
for ids in np.array_split(np.argsort(A.mean(1)),4):
    print(np.round(B[:,ids].mean(1),4))
print("fc1 row mean vs row-specific output corr", np.array([np.corrcoef(A.mean(1),r)[0,1] for r in B]))
print("B @ A row means/std/norm",np.stack([(B@A).mean(1),(B@A).std(1),np.linalg.norm(B@A,axis=1)],1))
print("fc1 b corr incoming mean",np.corrcoef(A.mean(1),b)[0,1])
