# WHY: Use least squares and decompositions between weight tensors only to examine class-aligned common directions in FC1.
import numpy as np
from scipy.stats import trim_mean
d=np.load("/work/head.npz")
V,b,U,a=(d[k] for k in ["fc2_w","fc2_b","fc1_w","fc1_b"])
np.set_printoptions(precision=5,suppress=True,linewidth=160)
X=np.column_stack([np.ones(128),V.T])
metrics=np.column_stack([
    U.mean(1), np.median(U,axis=1), trim_mean(U,.1,axis=1),
    (np.quantile(U,.1,axis=1)+np.quantile(U,.9,axis=1))/2,
    a
])
coef=np.linalg.lstsq(X,metrics,rcond=None)[0]
print("FC2 row coefficients for FC1 mean, median, trimmed mean, tail midpoint, bias:")
print(coef[1:])
print("Intercepts:",coef[0])
print("Residual stds:",(metrics-X@coef).std(0))
for lam in [.05,.1,.2,.5]:
    R=np.linalg.solve(X.T@X+np.diag([0]+[lam]*12),X.T@metrics)
    print("Ridge",lam,"coefficients for FC1 row mean:",R[1:,0])
B=np.linalg.lstsq(X,U,rcond=None)[0][1:]
print("Class-aligned FC1 directions: mean, std, positive fraction, lower/upper quartiles")
for j in range(12):
    print(j, B[j].mean(),B[j].std(),(B[j]>0).mean(),np.quantile(B[j],[.25,.75]))
u,s,vt=np.linalg.svd(U-U.mean(0),full_matrices=False)
print("FC1 leading singular values:",s[:15])
print("Leading input singular directions' mean:",vt[:15].mean(1))
print("FC2 alignment with leading FC1 left singular directions:")
print(V@u[:,:8])
np.savez("/work/head_alignment.npz",coef=coef, class_directions=B)
