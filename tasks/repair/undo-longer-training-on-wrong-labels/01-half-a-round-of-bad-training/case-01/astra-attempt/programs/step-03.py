# WHY: Use only weight statistics and weight-to-weight least squares to estimate coherent corruption directions.
import numpy as np
from scipy.stats import skew, kurtosis
D=np.load('/work/source_weights.npz')
A=D['fc1_w']; b=D['fc1_b']; B=D['fc2_w']
S=np.array([1,2,5,6,7,10]); T=np.array([0,11]); N=np.array([3,4,8,9])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
cat=np.array([0,5,7,10]); dog=np.array([1,2,6,11])
damage=(B[T].mean(0)-B[S].mean(0))
dc=B[0]-B[[5,7,10]].mean(0)
dd=B[11]-B[[1,2,6]].mean(0)
X=np.c_[np.ones(128),damage]
coef=np.linalg.lstsq(X,A.mean(1),rcond=None)[0]
print('rowmean on damage intercept/slope',coef, 'correlation',np.corrcoef(A.mean(1),damage)[0,1])
for features in [
    np.c_[np.ones(128),dc,dd],
    np.c_[np.ones(128),B.mean(0),damage],
    np.c_[np.ones(128),np.linalg.norm(B-B.mean(0),axis=0),dc,dd],
    np.c_[np.ones(128),B.T]
]:
    cf=np.linalg.lstsq(features,A.mean(1),rcond=None)[0]
    print('rowmean weight regression coeffs',cf,'resid std',np.std(A.mean(1)-features@cf))
v=np.linalg.lstsq(X,A,rcond=None)[0][1]
print('per-column damage coefficient quantiles',np.quantile(v,[0,.05,.25,.5,.75,.95,1]))
print('per-column damage coefficient',v)
cvnorm=np.linalg.norm(D['conv6_w'].reshape(128,-1),axis=1)
print('conv6 norm min/max',cvnorm.min(),cvnorm.max(), 'argmin',cvnorm.argmin())
print('corr column coeff vs conv6 bias,norm,Amean,Astd',
      [np.corrcoef(v,x)[0,1] for x in [D['conv6_b'],cvnorm,A.mean(0),A.std(0)]])
print('B weight skew by row',skew(B,axis=1))
print('B weight kurtosis by row',kurtosis(B,axis=1))
# Outgoing weight statistics in bins of first-layer row means.
idx=np.argsort(A.mean(1))
for ids in np.array_split(idx,8):
    print('bin','Amean',A[ids].mean(),'Anorm',np.linalg.norm(A[ids],axis=1).mean(),
          'B row means',B[:,ids].mean(1),'B row std',B[:,ids].std(1))
# Bias and input-column alignments to the same outgoing damage directions.
print('bias on damage',np.linalg.lstsq(X,b,rcond=None)[0])
print('B rows on A rowmean',np.linalg.lstsq(np.c_[np.ones(128),A.mean(1)],B.T,rcond=None)[0])
np.savez('/work/weight_drift_stats.npz',damage=damage,dc=dc,dd=dd,column_coefficient=v)
