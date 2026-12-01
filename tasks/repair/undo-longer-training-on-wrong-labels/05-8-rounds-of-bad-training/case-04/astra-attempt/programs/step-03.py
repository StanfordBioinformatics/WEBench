# WHY: Measure row/column structure and alignment of the two weight matrices, without computing activations.
import numpy as np
from scipy.stats import skew
np.set_printoptions(precision=4,suppress=True,linewidth=190)
A=W["fc1_w"]; b=W["fc1_b"]; B=W["fc2_w"]
S=[2,5,8,9,10,11]; K=[0,1,3,4,6,7]
print("row quantiles")
for j in range(12):
    print(j,np.quantile(B[j],[0,.05,.1,.25,.5,.75,.9,.95,1]),"skew",skew(B[j]))
print("fc1 column mean/std quantiles",np.quantile(A.mean(0),[0,.1,.5,.9,1]),np.quantile(A.std(0),[0,.1,.5,.9,1]))
print("correlations fc2 and fc1 row statistics")
summ=np.array([A.mean(1),np.linalg.norm(A,axis=1),b,(A>0).mean(1),B[S].mean(0),B[K].mean(0)])
print(np.corrcoef(np.r_[B,summ])[:12,12:])
print("centered fc2 correlations\n",np.corrcoef(B))
print("S centered SVD",np.linalg.svd(B[S]-B[S].mean(1,keepdims=True),compute_uv=False))
print("per-neuron table: index, fc1 sum, bias, norm; 12 output weights")
for i in np.argsort(B[S].mean(0)):
    print(i, *np.round([A[i].sum(),b[i],np.linalg.norm(A[i])],3), np.round(B[:,i],3))
