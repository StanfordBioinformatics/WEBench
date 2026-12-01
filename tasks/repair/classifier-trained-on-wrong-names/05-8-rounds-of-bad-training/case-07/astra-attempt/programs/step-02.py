# WHY: Measure head-weight structure and correlations to identify shared damage directions.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=170)
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
removed=np.array([0,1,2,4,5,6,7,8,10]); kept=np.array([3,9,11])
print("fc2 rows: index, mean, std, norm, bias, quantiles")
for i in range(12):
    print(i,B[i].mean(),B[i].std(),np.linalg.norm(B[i]),b[i],np.quantile(B[i],[0,.1,.25,.5,.75,.9,1]))
print("fc2 row correlations\n",np.corrcoef(B))
print("fc2 Gram\n",B@B.T)
for name,X in [("fc1",A),("fc1 aug",np.c_[A,a]),("fc2",B),("fc2 row-centered",B-B.mean(1,keepdims=True))]:
    u,s,v=np.linalg.svd(X,full_matrices=False)
    print(name,"singular",s[:30])
print("fc1 row norm quantiles",np.quantile(np.linalg.norm(A,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 bias quantiles",np.quantile(a,[0,.1,.25,.5,.75,.9,1]))
print("columns: neuron, fc1norm, fc1mean, fc1bias, removedmean, keptmean, fc2std, fc2min, fc2max")
for i in range(128):
    print(i,*np.round([np.linalg.norm(A[i]),A[i].mean(),a[i],B[removed,i].mean(),B[kept,i].mean(),B[:,i].std(),B[:,i].min(),B[:,i].max()],4))
u,s,v=np.linalg.svd(A,full_matrices=False)
descs=np.array([A.mean(1),a,np.linalg.norm(A,axis=1),B[removed].mean(0),B[kept].mean(0),B.std(0)])
print("descriptor corr: fc1 mean,bias,norm,removedmean,keptmean,fc2std\n",np.corrcoef(descs))
print("correlations left fc1 components with output rows\n",np.corrcoef(np.r_[u[:,:12].T,B])[:12,12:])
