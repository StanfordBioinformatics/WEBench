# WHY: Measure head-only correlations and distributions to separate shared suppression from retained class structure.
import numpy as np
Z=np.load('/work/source_weights.npz')
A=Z['fc1_w']; a=Z['fc1_b']; B=Z['fc2_w']; b=Z['fc2_b']
S=np.array([2,5,8,9,10,11]); T=np.array([3,6]); K=np.array([0,1,4,7])
np.set_printoptions(precision=4,suppress=True,linewidth=200)
print("B quantiles\n",np.percentile(B,[0,10,25,50,75,90,100],axis=1).T)
print("A rowmean quantiles",np.percentile(A.mean(1),[0,10,25,50,75,90,100]))
print("A colmean quantiles",np.percentile(A.mean(0),[0,10,25,50,75,90,100]))
print("A rownorm quantiles",np.percentile(np.linalg.norm(A,axis=1),[0,10,25,50,75,90,100]))
print("correlations B with A row mean",np.array([np.corrcoef(r,A.mean(1))[0,1] for r in B]))
print("correlations B with A row norm",np.array([np.corrcoef(r,np.linalg.norm(A,axis=1))[0,1] for r in B]))
print("correlations B with A bias",np.array([np.corrcoef(r,a)[0,1] for r in B]))
print("B avg col, row means correlation",np.corrcoef(np.stack([B.mean(0),B[S].mean(0),B[T].mean(0),B[K].mean(0),A.mean(1),a,np.linalg.norm(A,axis=1)])))
u,s,v=np.linalg.svd(np.c_[A,a],full_matrices=False)
print("B alignment with A left singular modes: rows0..11 columns0..19\n",B@u[:,:20])
print("A modes alignment with positive hidden mean\n",np.stack([s[:24],u[:,:24].sum(0),u[:,:24].T@a]))
print("hidden table: id, A mean, norm, bias, B mean suppressed/targets/untouched, B max and max index")
order=np.argsort(A.mean(1))
for i in order:
    print(i, *[round(float(x),4) for x in [A[i].mean(),np.linalg.norm(A[i]),a[i],B[S,i].mean(),B[T,i].mean(),B[K,i].mean(),B[:,i].max()]], int(B[:,i].argmax()))
print("B B.T\n",B@B.T)
print("B A means", (B@A).mean(1))
print("B A row norms",np.linalg.norm(B@A,axis=1))
