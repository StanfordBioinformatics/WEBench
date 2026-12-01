# WHY: Measure weight-only signatures of suppression and head-layer alignment.
import numpy as np
A = np.asarray(W["fc1_w"])
b = np.asarray(W["fc1_b"])
B = np.asarray(W["fc2_w"])
dest = [0,2,6]
lost = [1,3,4,5,7,8,9,10,11]
groups = [[0,3,5,8], [2,1,4,10], [6,7,9,11]]
print("cell: Amean Anorm bias | Bmean lostmean destmean Bstd | groupmeans")
for j in range(128):
    print(f"{j:3d}: {A[j].mean(): .4f} {np.linalg.norm(A[j]):.3f} {b[j]: .3f} | "
          f"{B[:,j].mean(): .4f} {B[lost,j].mean(): .4f} {B[dest,j].mean(): .4f} {B[:,j].std():.4f} | "
          + " ".join(f"{B[g,j].mean(): .3f}" for g in groups))
print("correlations Amean,Abias,Anorm,Bmean,lostmean,destmean,Bstd:")
features = [A.mean(1), b, np.linalg.norm(A,axis=1), B.mean(0),B[lost].mean(0),B[dest].mean(0),B.std(0)]
print(np.round(np.corrcoef(features),3))
print("fc1 row means quantiles", np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 column means quantiles", np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("fc2 quantiles by row:")
for j in range(12):
    print(j,np.round(np.quantile(B[j],[0,.1,.25,.5,.75,.9,1]),4))
print("fc2 * fc1, per-row norms, means:", np.linalg.norm(B@A,axis=1),(B@A).mean(1))
print("fc2 Gram\n",np.round(B@B.T,3))
