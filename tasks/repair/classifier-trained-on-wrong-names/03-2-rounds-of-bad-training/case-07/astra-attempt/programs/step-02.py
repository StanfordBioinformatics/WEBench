# WHY: Measure weight-only merger contrasts, neuron statistics, and layer alignment.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=200)
A=np.c_[W["fc1_w"],W["fc1_b"]]; B=np.c_[W["fc2_w"],W["fc2_b"]]
groups=[[0,5,6,9],[2,1,7,10],[4,3,8,11]]
T=np.zeros((3,12)); C=np.zeros((3,12))
for i,g in enumerate(groups):
    T[i,g]=.25
    C[i,g[0]]=1
    C[i,g[1:]]=-1/3
print("group mean weights norm, mean, bias", np.c_[np.linalg.norm(T@B[:,:128],axis=1), (T@B[:,:128]).mean(1), (T@B)[:,-1]])
D=C@B
print("merger contrast norm/mean/std/bias", np.c_[np.linalg.norm(D[:,:128],axis=1), D[:,:128].mean(1), D[:,:128].std(1), D[:,-1]])
print("merger contrasts correlations",np.corrcoef(D[:,:128]))
print("merger contrast svals",np.linalg.svd(D,compute_uv=False))
m=A[:,:128].mean(1)
b=A[:,-1]
print("fc1 row mean quantiles",np.quantile(m,[0,.05,.25,.5,.75,.95,1]))
print("fc1 row std quantiles",np.quantile(A[:,:128].std(1),[0,.05,.25,.5,.75,.95,1]))
print("correlations of fc1 mean,bias,norm and fc2 mean,range,merger contrast")
X=np.stack([m,b,np.linalg.norm(A[:,:128],axis=1),B[:,:128].mean(0),np.ptp(B[:,:128],axis=0),D[:,:128].mean(0)])
print(np.corrcoef(X))
print("neuron stats: index, fc1_mean,bias,std; fc2_mean,std; merger_contrast; groupmeans")
stats=np.c_[np.arange(128),m,b,A[:,:128].std(1),B[:,:128].mean(0),B[:,:128].std(0),D[:,:128].mean(0),(T@B[:,:128]).T]
print(stats[np.argsort(m)])
u,s,vt=np.linalg.svd(A,full_matrices=False)
print("fc1 top-left singular vectors correlations with fc2 rows:")
print((B[:,:128]@u[:,:12])/np.linalg.norm(B[:,:128],axis=1)[:,None])
print("fc1 top-left correlations with fc2 contrasts:")
print((D[:,:128]@u[:,:12])/np.linalg.norm(D[:,:128],axis=1)[:,None])
print("fc1 top-right mean:", vt[:12,:128].mean(1))
print("fc1 left projections m,b:", np.c_[u[:,:12].T@m, u[:,:12].T@b])
