# WHY: Measure weight distributions and cross-layer alignments to characterize fine-tuning drift.
import numpy as np
d=np.load('/work/source_head.npz'); A=d['A']; a=d['a']; B=d['B']; b=d['b']
np.set_printoptions(precision=4,suppress=True,linewidth=200)
qs=[0,.05,.1,.25,.5,.75,.9,.95,1]
print('B row quantiles',qs)
print(np.quantile(B,qs,axis=1).T)
print('positive fraction', (B>0).mean(1))
print('column sums of B quantiles',np.quantile(B.sum(0),qs))
print('row-centered B cosine')
C=B-B.mean(1,keepdims=True)
print(C@C.T/np.outer(np.linalg.norm(C,axis=1),np.linalg.norm(C,axis=1)))
print('fc1 row stats quantiles [norm, mean, std, bias]')
print(np.quantile(np.array([np.linalg.norm(A,axis=1),A.mean(1),A.std(1),a]),qs,axis=1).T)
print('correlations with fc1 row norm / mean / bias')
stats=np.array([np.linalg.norm(A,axis=1),A.mean(1),a,B.mean(0),np.max(B,axis=0)])
print(np.corrcoef(np.vstack([B,stats]))[:12,12:])
print('B Gram of A:',B@(A@A.T)@B.T)
print('fc1 total alignment each row vs B', (B@A).mean(1))
# Describe hidden neurons using weights alone.
print('highest fc1 row means: index, mean, bias, output weights')
for i in np.argsort(A.mean(1))[-15:]:
    print(i,round(A[i].mean(),4),round(a[i],4),B[:,i])
print('lowest fc1 row means:')
for i in np.argsort(A.mean(1))[:10]:
    print(i,round(A[i].mean(),4),round(a[i],4),B[:,i])
print('top output weights with fc1-row norm, mean')
for c in range(12):
    ii=np.argsort(B[c])[-8:][::-1]
    print(c,ii,np.round(B[c,ii],4),np.round(A.mean(1)[ii],4))
