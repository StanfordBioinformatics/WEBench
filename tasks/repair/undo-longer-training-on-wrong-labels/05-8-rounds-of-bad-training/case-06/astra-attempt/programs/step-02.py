# WHY: Measure weight-only correlations and distributions to characterize suppression.
import numpy as np
z=np.load('/work/source_weights.npz')
A=z['fc1_w']; a=z['fc1_b']; B=z['fc2_w']; b=z['fc2_b']
S=np.array([0,3,6,7,8,10]); T=np.array([1,2]); K=np.array([4,5,9,11])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print('fc2 row quantiles')
for j in range(12):
    print(j,np.quantile(B[j],[0,.05,.25,.5,.75,.95,1]),'positive',sum(B[j]>0))
print('first layer per-row: mean, norm, bias, second-layer weights')
for i in np.argsort(B[S].mean(0))[:25]:
    print(i, round(A[i].mean(),4), round(np.linalg.norm(A[i]),4),round(a[i],4), B[:,i])
print('least suppressed columns')
for i in np.argsort(B[S].mean(0))[-15:]:
    print(i,round(A[i].mean(),4),round(np.linalg.norm(A[i]),4),round(a[i],4),B[:,i])
print('singular values removed rows, raw and column centered',
      np.linalg.svd(B[S],compute_uv=False),
      np.linalg.svd(B[S]-B[S].mean(0),compute_uv=False))
print('fc1 row-mean quantiles:',np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print('fc1 row-norm quantiles:',np.quantile(np.linalg.norm(A,axis=1),[0,.1,.25,.5,.75,.9,1]))
F=np.stack([A.mean(1),np.linalg.norm(A,axis=1),a,B[S].mean(0),B[T].mean(0),B[K].mean(0)])
print('correlations of incoming mean/norm/bias and outgoing group means:\n', np.corrcoef(F))
print('B@A row norms',np.linalg.norm(B@A,axis=1))
print('B@A row mean',(B@A).mean(1))
print('fc1 column mean/std/norm quantiles')
for f in (A.mean(0),A.std(0),np.linalg.norm(A,axis=0)):
    print(np.quantile(f,[0,.1,.25,.5,.75,.9,1]))
np.savez('/work/head_stats.npz', A=A,a=a,B=B,b=b,S=S,T=T,K=K)
