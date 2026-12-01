# WHY: Examine weight-only estimates of common-mode drift and backbone channel scaling; no inputs or activations are computed.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=190)
A=W['fc1_w']; ab=W['fc1_b']; B=W['fc2_w']; bb=W['fc2_b']
targets=[4,9,8]; lost=[0,1,2,3,5,6,7,10,11]
mu=B.mean(0); T=B[targets].mean(0); L=B[lost].mean(0)
Q=np.c_[np.ones(128),mu]
t=T-Q@np.linalg.lstsq(Q,T,rcond=None)[0]
print('target mean after removing common output direction and constant:')
print('norm',np.linalg.norm(t),'range',t.min(),t.max())
for name,v in [('targetMean',T),('targetResidual',t),('targetMinusLost',T-L)]:
    vc=v-v.mean()
    ar=A.mean(1)
    beta=(vc@(ar-ar.mean()))/(vc@vc)
    betab=(vc@(ab-ab.mean()))/(vc@vc)
    print(name,'fc1 row-mean slope',beta,'fc1 bias slope',betab,
          'row-mean correlation',np.corrcoef(v,ar)[0,1],
          'bias correlation',np.corrcoef(v,ab)[0,1],
          'row-mean remaining sd',np.std(ar-beta*vc))
    coefs=vc@A/(vc@vc)
    print('per-column slope quantiles',np.quantile(coefs,[0,.1,.25,.5,.75,.9,1]),'positive',np.sum(coefs>0))
    print('bias slope',betab)
for k in range(1,7):
    C=W[f'conv{k}_w']
    norms=np.linalg.norm(C.reshape(len(C),-1),axis=1)
    sums=C.reshape(len(C),-1).sum(1)
    print('conv',k,'norm quantiles',np.quantile(norms,[0,.1,.25,.5,.75,.9,1]),
          'bias/sum corr',np.corrcoef(sums,W[f'conv{k}_b'])[0,1])
C=W['conv6_w']
c6n=np.linalg.norm(C.reshape(128,-1),axis=1)
c6sum=C.sum((1,2,3))
print('conv6norms:',c6n)
print('fc1 input column norm vs conv6 output norm correlation',np.corrcoef(np.linalg.norm(A,axis=0),c6n)[0,1])
print('fc1 column mean vs conv6 norm corr',np.corrcoef(A.mean(0),c6n)[0,1])
# Compare projections onto several directions derived from weight statistics.
for name,v in [('uniform',np.ones(128)),('conv6Norm',c6n),('fc1ColumnNorm',np.linalg.norm(A,axis=0))]:
    v=v/np.linalg.norm(v)
    ar=A@v
    beta=(t@ar)/(t@t)
    print('input direction',name,'slope of projected fc1 weights onto targetResidual',beta,
          'corr',np.corrcoef(t,ar)[0,1])
print('fc1 norm, mean, bias for common-mode extremes:')
for i in np.r_[np.argsort(A.mean(1))[:8],np.argsort(A.mean(1))[-12:]]:
    print(i, np.round([np.linalg.norm(A[i]),A[i].mean(),ab[i],T[i],t[i],mu[i]],5))
