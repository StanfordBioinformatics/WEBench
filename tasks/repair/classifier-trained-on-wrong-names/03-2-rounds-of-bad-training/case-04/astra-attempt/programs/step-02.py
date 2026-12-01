# WHY: Measure correlations and low-rank structure between supplied head weights, without evaluating inputs.
import numpy as np
z=np.load('/work/source_weights.npz')
A=z['fc1_w']; a=z['fc1_b']; B=z['fc2_w']; b=z['fc2_b']
groups=[[0,1,3,6],[2,7,8,10],[4,5,9,11]]
targets=[1,7,11]; lost=[i for i in range(12) if i not in targets]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
C=A.mean(axis=1); R=np.linalg.norm(A,axis=1)
print('fc1 row means range',C.min(),C.max(),'std',C.std())
print('fc1 row norms range',R.min(),R.max())
print('corr fc1 means vs fc2 rows',np.corrcoef(np.vstack([C,B]))[0,1:])
print('corr fc1 biases vs fc2 rows',np.corrcoef(np.vstack([a,B]))[0,1:])
print('fc2 columns mean sorted',np.sort(B.mean(axis=0)))
print('lost mean norm',np.linalg.norm(B[lost].mean(axis=0)), 'target mean norm',np.linalg.norm(B[targets].mean(axis=0)))
print('fc2 means per selected fc1-mean quartile')
for j,idx in enumerate(np.array_split(np.argsort(C),4)):
    print(j, 'mean fc1 mean',C[idx].mean(), 'mean norm',R[idx].mean(), 'fc2 means',B[:,idx].mean(axis=1))
print('fc1 means / fc2 mean / lost mean / target mean / rownorm / bias sorted by fc1mean')
data=np.array([C,B.mean(axis=0),B[lost].mean(axis=0),B[targets].mean(axis=0),R,a]).T
print(data[np.argsort(C)])
u,s,v=np.linalg.svd(A,full_matrices=False)
print('top singular alignment to ones',u[:,:12].T@np.ones(128)/np.sqrt(128))
print('right singular alignment to ones',v[:12]@np.ones(128)/np.sqrt(128))
print('fc2 times top fc1 left vectors',B@u[:,:12])
print('fc2 @ fc1 mean',B@C)
print('norm(fc2 @ fc1) rows',np.linalg.norm(B@A,axis=1))
print('fc2 centered across units corr')
BB=B-B.mean(axis=1,keepdims=True)
print(BB@BB.T / np.linalg.norm(BB,axis=1)[:,None]/np.linalg.norm(BB,axis=1)[None,:])
