# WHY: Quantify shared-direction and inter-layer alignment that could identify low-rank fine-tuning drift.
import numpy as np
from scipy.stats import skew
d=np.load("/work/head.npz"); A,b,B,c=[d[k] for k in ["A","b","B","c"]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
un=[0,3,6,7]; rem=[1,2,4,8,10,11]; rec=[5,9]
print("fc2 quantiles per class:\n",np.quantile(B,[0,.1,.25,.5,.75,.9,1],axis=1).T)
print("fc2 skew:",skew(B,axis=1))
print("fc1 row mean quantiles:",np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 column mean quantiles:",np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
u,s,v=np.linalg.svd(A,full_matrices=False)
print("top singular vectors: singular value, overlap with uniform output/input")
for i in range(12):
    print(i,s[i],u[:,i].sum()/np.sqrt(128),v[i].sum()/np.sqrt(128))
print("fc2 projection on fc1 left singular vectors:\n",B@u[:,:12])
print("correlation fc1 row mean with fc2 each class:",np.corrcoef(np.vstack([A.mean(1),B]))[0,1:])
print("mean and norm of conv6 biases:",np.mean(W["conv6_b"]),np.linalg.norm(W["conv6_b"]))
print("conv6 bias:",W["conv6_b"])
n6=np.linalg.norm(W["conv6_w"].reshape(128,-1),axis=1)
print("conv6 output filter norm quantiles:",np.quantile(n6,[0,.1,.5,.9,1]))
print("corr conv6 bias/norm/fc1 column mean:\n",np.corrcoef([W["conv6_b"],n6,A.mean(0)]))
print("fc1 vs fc2 backprojection mean (per class):", (B@A).mean(1))
print("fc1 row mean stats conditional on biggest fc2:")
for j in range(12):
    sel=np.argmax(B,axis=0)==j
    print(j,sel.sum(),A[sel].mean(),b[sel].mean(),np.linalg.norm(A[sel],axis=1).mean())
np.savez("/work/geometry.npz",u=u,s=s,v=v,n6=n6)
