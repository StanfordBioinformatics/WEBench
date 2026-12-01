# WHY: Compare weight-distribution shifts and bias/weight alignment under a class-symmetric healthy-weight prior.
import numpy as np
from scipy.stats import linregress
w=np.load('/work/source_weights.npz')
A=w['fc1_w']; a=w['fc1_b']; B=w['fc2_w']; b=w['fc2_b']
cat=B[0]-B[[5,7,10]].mean(0)
dog=B[11]-B[[1,2,6]].mean(0)
C=np.c_[cat,dog]; X=np.c_[np.ones(128),C]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
for name,y in [('A rowmean',A.mean(1)),('A rowmedian',np.median(A,axis=1)),
               ('A midquantile',(np.quantile(A,.1,axis=1)+np.quantile(A,.9,axis=1))/2),
               ('fc1 bias',a)]:
    co=np.linalg.lstsq(X,y,rcond=None)[0]
    res=y-X@co
    se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.dot(res,res)/(128-3))
    print(name, 'coef',co,'se',se,'r2',1-np.var(res)/np.var(y),'resstd',np.std(res))
print('A mean bias corr',np.corrcoef(A.mean(1),a)[0,1],'bias mean',a.mean())
print('A summary raw/centered contrast corrected/halfshift corrected')
co=np.linalg.lstsq(X,A.mean(1),rcond=None)[0][1:]
for m in [0,.5,1]:
    d=(C-C.mean(0)*(1-m))@co
    Anew=A-d[:,None]
    print(m,'mean/std',Anew.mean(),Anew.std(),'rowmean q',np.quantile(Anew.mean(1),[0,.1,.25,.5,.75,.9,1]))
print('Pooled B weight affine distribution fits vs unaffected')
qs=np.linspace(.05,.95,19); ref=np.quantile(B[[3,4,8,9]].ravel(),qs)
for label,ids in [('missing',[1,2,5,6,7,10]),('missingcat',[5,7,10]),('missingdog',[1,2,6]),('sinks',[0,11]),('cat',[0,5,7,10]),('dog',[11,1,2,6])]:
    q=np.quantile(B[ids].ravel(),qs)
    fit=linregress(q,ref)
    print(label,'mean std',B[ids].mean(),B[ids].std(),'affine scale/offset',fit.slope,fit.intercept, 'qres',np.sqrt(np.mean((fit.slope*q+fit.intercept-ref)**2)))
    print('q at .1 .25 .5 .75 .9',np.quantile(B[ids],[.1,.25,.5,.75,.9]))
print('unaffected ref',np.quantile(B[[3,4,8,9]],[.1,.25,.5,.75,.9]))
print('B group means of mean/bias and row within-group mean contrasts')
for ids in [[0,5,7,10],[11,1,2,6],[3,4,8,9]]:
    print(ids,B[ids].mean(),b[ids].mean(),np.c_[B[ids].mean(1),b[ids]])
# Leave-one-hidden-unit-block-out uncertainty of the two weight-only regression coefficients.
rng=np.random.default_rng(471)
coefs=[]
for _ in range(1000):
    ix=rng.integers(128,size=128)
    coefs.append(np.linalg.lstsq(X[ix],A.mean(1)[ix],rcond=None)[0])
print('weight-statistic bootstrap quantiles',np.quantile(coefs,[.025,.5,.975],axis=0))
