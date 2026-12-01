# WHY: Measure weight-only offsets, group contrasts, and alignment between the two head layers.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
A=np.c_[W['fc1_w'],W['fc1_b']]
B=np.c_[W['fc2_w'],W['fc2_b']]
groups=[[0,1,4,11],[2,6,7,9],[3,5,8,10]]
tgt=[4,9,8]; lost=[0,1,2,3,5,6,7,10,11]
print('fc2 row mean/std/min/max and quantiles:')
for j in range(12):
    v=B[j,:128]
    print(j,np.round([v.mean(),v.std(),v.min(),v.max(),*np.quantile(v,[.1,.25,.5,.75,.9])],4))
print('fc1 row means range:',np.quantile(A[:,:128].mean(1),[0,.1,.25,.5,.75,.9,1]))
print('fc1 column means range:',np.quantile(A[:,:128].mean(0),[0,.1,.25,.5,.75,.9,1]))
print('fc1 row bias and mean correlations with B:')
X=np.array([A[:,:128].mean(1),np.linalg.norm(A[:,:128],axis=1),A[:,128],A[:,:128].max(1),A[:,:128].min(1)])
print(np.corrcoef(np.r_[B[:,:128],X])[12:,:12])
print('fc2 row correlations:\n',np.corrcoef(B[:,:128]))
print('fc2 row-centered gram:\n',(B[:,:128]-B[:,:128].mean(1,keepdims=True))@(B[:,:128]-B[:,:128].mean(1,keepdims=True)).T)
print('fc1 row norm quantiles',np.quantile(np.linalg.norm(A,axis=1),[0,.1,.25,.5,.75,.9,1]))
print('fc2 & fc1 by hidden unit: index, fc1 norm/mean/bias, output coefficients')
for i in np.argsort(np.linalg.norm(A,axis=1))[::4]:
    print(i, np.round([np.linalg.norm(A[i]),A[i,:128].mean(),A[i,128]],3),np.round(B[:,i],3))
# Pure matrix compositions and spectral alignments, not activations.
BA=B[:,:128]@A
print('composed-head row means/std/bias:')
for j in range(12):
    print(j,np.round([BA[j,:128].mean(),BA[j,:128].std(),BA[j,128]],4))
u,s,v=np.linalg.svd(A,full_matrices=False)
print('fc2 projection onto top fc1 left singular vectors:\n',np.round(B[:,:128]@u[:,:12],3))
print('fc1 top left singular vectors means:',u[:,:12].mean(0))
print('fc1 top right singular vectors means:',v[:12,:128].mean(1))
np.savez('/work/head_stats.npz',groups=np.array(groups),tgt=tgt,lost=lost)
