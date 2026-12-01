# WHY: Inspect supplied weight arrays and head statistics without evaluating the network.
import numpy as np
print(type(W))
print(list(W.keys()))
F=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
A=np.asarray(W["fc1_w"])
a=np.asarray(W["fc1_b"])
np.savez("/work/head.npz", F=F,b=b,A=A,a=a)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("fc2 row: bias, mean, std, norm, min, max, positive fraction")
for j in range(12):
    f=F[j]
    print(j, np.r_[b[j],f.mean(),f.std(),np.linalg.norm(f),f.min(),f.max(),np.mean(f>0)])
print("fc2 row mean quantiles")
print(np.quantile(F,[0,.05,.25,.5,.75,.95,1],axis=1))
print("fc1 bias", np.quantile(a,[0,.1,.25,.5,.75,.9,1]))
print("fc1 row means",np.quantile(A.mean(axis=1),[0,.1,.25,.5,.75,.9,1]))
