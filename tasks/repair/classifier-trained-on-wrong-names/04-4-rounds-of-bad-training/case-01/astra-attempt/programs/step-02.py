# WHY: Analyze weight distributions and cross-layer alignment to distinguish shared damage from class-specific structure.
import numpy as np
Z=np.load('/work/source_weights.npz')
A=Z['fc1_w']; a=Z['fc1_b']; B=Z['fc2_w']; b=Z['fc2_b']
groups=[[0,5,7,10],[1,2,8,11],[3,4,6,9]]
targets=[7,2,3]; lost=[0,1,4,5,6,8,9,10,11]
np.set_printoptions(precision=4,suppress=True,linewidth=200)
print('B quantiles per class:')
print(np.quantile(B,[0,.1,.25,.5,.75,.9,1],axis=1).T)
print('A row means quantiles:',np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print('A col means quantiles:',np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print('B col means quantiles:',np.quantile(B.mean(0),[0,.1,.25,.5,.75,.9,1]))
print('Corr of each B row with A row means, row norm, bias:')
print(np.corrcoef(np.vstack([B,A.mean(1),np.linalg.norm(A,axis=1),a]))[:12,12:])
print('B row-centered Gram:')
Bc=B-B.mean(1,keepdims=True)
print(Bc@Bc.T)
u,s,v=np.linalg.svd(np.c_[A,a],full_matrices=False)
print('B projections onto leading left A directions:')
print(B@u[:,:12])
print('A mean/bias projections:',np.c_[A.mean(1)@u[:,:12],a@u[:,:12]])
print('Correlations of B rows:',np.corrcoef(B))
print('Correlations of aggregate B rows with A summaries:')
agg=np.array([B.mean(0),B[lost].mean(0),B[targets].mean(0)]+[B[g].mean(0) for g in groups])
print(np.corrcoef(np.vstack([agg,A.mean(1),a,np.linalg.norm(A,axis=1)])))
print('Alignment singular values:',np.linalg.svd(B@u[:,:12],compute_uv=False))
print('First-layer row sums, bias, output sums for every hidden unit:')
print(np.c_[np.arange(128),A.mean(1),a,B.mean(0),B[targets].mean(0),B[lost].mean(0)])
