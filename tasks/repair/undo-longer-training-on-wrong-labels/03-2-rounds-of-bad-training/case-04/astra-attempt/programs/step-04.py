# WHY: Estimate a weight-only activity proxy and compare output-group drift estimates without evaluating the classifier.
import numpy as np
from scipy.special import expit
np.set_printoptions(precision=5,suppress=True,linewidth=200)
F=np.asarray(W['fc1_w']); C=np.asarray(W['fc2_w']); b=np.asarray(W['fc1_b'])
un=np.array([0,1,4,7]); sup=np.array([2,5,8,9,10,11]); tar=np.array([3,6])
r=F.mean(1); q=F.std(1)
# Residual output energy excludes the constant and the two relabelling signatures.
L=np.zeros((12,3)); L[:,0]=1
L[[2,8,10],1]=-1; L[3,1]=1
L[[5,9,11],2]=-1; L[6,2]=1
Q=np.linalg.qr(L)[0]
R=(np.eye(12)-Q@Q.T)@C
s=np.sqrt(np.sum(R*R,axis=0)/9)
print('correlations r, row-std, residual-output-rms')
print(np.corrcoef(np.array([r,q,s])))
print('weakest 24 fc1 row dispersions: index, mean, std, output residual rms, group means')
idx=np.argsort(q)[:24]
print(np.c_[idx,r[idx],q[idx],s[idx],C[un][:,idx].mean(0),C[sup][:,idx].mean(0),C[tar][:,idx].mean(0),b[idx]])
print('group means by fc1 dispersion octiles')
for idx in np.array_split(np.argsort(q),8):
    print(np.r_[q[idx].mean(),r[idx].mean(),s[idx].mean(),C[un][:,idx].mean(),C[sup][:,idx].mean(),C[tar][:,idx].mean()])
print('group means by residual output energy octiles')
for idx in np.array_split(np.argsort(s),8):
    print(np.r_[s[idx].mean(),r[idx].mean(),q[idx].mean(),C[un][:,idx].mean(),C[sup][:,idx].mean(),C[tar][:,idx].mean()])
print('pooled quantiles un/sup/tar')
for ids in [un,sup,tar]:
    print(C[ids].mean(),C[ids].std(),np.quantile(C[ids],[.01,.05,.1,.25,.5,.75,.9,.95,.99]))
# Moment-based correction estimates, using only weight statistics.
for name,a in [
    ('uniform',np.ones(128)),
    ('dispersion',expit((q-.054)/.004)),
    ('rowmean',expit((r+.018)/.007)),
    ('combined',expit((q-.054)/.004)*(.7+.3*expit((r+.018)/.007)))
]:
    a=a/a.mean()
    mu=C[un].mean()
    ds=mu-C[sup].mean()
    dt=C[tar].mean()-mu
    Cr=C.copy();Cr[sup]+=ds*a;Cr[tar]-=dt*a
    d=Cr[tar].mean(0)-Cr[sup].mean(0)
    slope=np.dot(d-d.mean(),r-r.mean())/np.dot(d-d.mean(),d-d.mean())
    print(name,'factor quantiles',np.quantile(a,[0,.1,.5,.9,1]),'shifts',ds,dt,
          'post-contrast/rowmean correlation',np.corrcoef(d,r)[0,1],'slope',slope,
          'post group std',Cr[sup].std(),Cr[tar].std())
