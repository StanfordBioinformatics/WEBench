# WHY: Inspect weight-only head statistics for signs of label suppression; no network is run.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=160)
print("Keys:", list(W.keys()))
V=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
U=np.asarray(W["fc1_w"])
a=np.asarray(W["fc1_b"])
groups=[[0,3,6,9],[1,2,7,8],[4,5,10,11]]
print("class: bias, mean, std, norm, min, max, fraction positive, quantiles(10,25,50,75,90)")
for j in range(12):
    print(j, np.round([b[j], V[j].mean(), V[j].std(), np.linalg.norm(V[j]), V[j].min(), V[j].max(), (V[j]>0).mean()],5),
          np.quantile(V[j],[.1,.25,.5,.75,.9]))
print("FC2 row Gram normalized:")
N=V/np.linalg.norm(V,axis=1,keepdims=True)
print(N@N.T)
print("FC1 weight statistics:", U.mean(), U.std(), U.min(), U.max())
print("FC1 bias statistics:", a.mean(), a.std(), a.min(), a.max())
print("FC2 column sums quantiles:", np.quantile(V.sum(0), [0,.1,.25,.5,.75,.9,1]))
np.savez("/work/head.npz", fc2_w=V,fc2_b=b,fc1_w=U,fc1_b=a)
