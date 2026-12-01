# WHY: Measure weight-only correlations, shared shifts, and alignment between adjacent head layers.
import numpy as np
D=np.load('/work/original.npz')
A=np.c_[D['fc1_w'],D['fc1_b']]
B=np.c_[D['fc2_w'],D['fc2_b']]
groups=[[0,5,10,7],[1,4,6,9],[2,3,8,11]]
don=np.array([0,1,2,3,4,5,6,8,10]); tar=np.array([7,9,11])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("A colmeans mean/std",A.mean(0).mean(),A.mean(0).std())
print("A rowmeans mean/std",A[:,:128].mean(1).mean(),A[:,:128].mean(1).std())
print("A bias correlations to rowmeans/norms",np.corrcoef(np.array([A[:,-1], A[:,:128].mean(1),np.linalg.norm(A[:,:128],axis=1)])))
print("B means donors,target by neuron, corr to A rowmean and bias")
stats=np.array([B[don,:128].mean(0),B[tar,:128].mean(0),B[:,:128].mean(0),A[:,:128].mean(1),A[:,-1],np.linalg.norm(A,axis=1)])
print(np.corrcoef(stats))
print("quantiles stats",np.quantile(stats,[0,.1,.25,.5,.75,.9,1],axis=1).T)
C=B[:,:128]-B[:,:128].mean(0)
u,s,v=np.linalg.svd(A,full_matrices=False)
print("fc1 leading sv vs fc2 alignment")
for i in range(15):
    print(i,round(s[i],4),"B.u",np.round(C@u[:,i],3),"rowmean-dir",round(u[:,i]@np.ones(128)/128**.5,3),
          "input mean-dir",round(v[i,:128]@np.ones(128)/128**.5,3))
print("B singular left vectors")
u2,s2,v2=np.linalg.svd(B,full_matrices=False)
print(s2)
print(u2)
print("neurons: i Amean Abias Anorm BdonMean BtarMean Bsum Bdon-range Btar-range")
for i in np.argsort(A[:,:128].mean(1)):
    print(i, *np.round([A[i,:128].mean(),A[i,-1],np.linalg.norm(A[i]),B[don,i].mean(),B[tar,i].mean(),B[:,i].sum(),np.ptp(B[don,i]),np.ptp(B[tar,i])],4))
