# WHY: Estimate parameter-distribution shifts using unaffected output rows as controls, and inspect the first-layer contrast relation.
import numpy as np
from scipy import stats
D=np.load('/work/weights.npz'); A=D['fc1_w']; B=D['fc2_w']; b=D['fc2_b']
N=np.array([1,2,7,10]); S=np.array([0,4,5,6,8,11]); T=np.array([3,9])
np.set_printoptions(precision=6,suppress=True,linewidth=180)
m=B.mean(1); sd=B.std(1)
for power in [1,2]:
 X=np.c_[np.ones(12),sd**power]
 coef=np.linalg.lstsq(X[N],m[N],rcond=None)[0]
 pred=X@coef
 print('moment power',power,'coeff',coef,'residual controls',m[N]-pred[N])
 print('row mean correction',pred-m)
print('skewness',stats.skew(B,axis=1))
print('kurtosis',stats.kurtosis(B,axis=1))
Bc=B-m[:,None]
qd=Bc[[4,8,11]].mean(0)-Bc[3]
qc=Bc[[0,5,6]].mean(0)-Bc[9]
q=qd+qc
print('q quantiles',np.quantile(q,[0,.1,.25,.5,.75,.9,1]))
for inds in np.array_split(np.argsort(q),8):
 print('q bin', 'qmean',q[inds].mean(),'Amean',A[inds].mean(),'qstd',q[inds].std())
for scale in [.03,.05,.1,.2,.4,1.,100.]:
 F=np.stack([np.tanh(qd/scale),np.tanh(qc/scale)],axis=1)
 F-=F.mean(0)
 coef=np.linalg.lstsq(F,A.mean(1)-A.mean(),rcond=None)[0]
 err=A.mean(1)-A.mean()-F@coef
 print('two-contrast tanh scale',scale,'coef',coef,'residual SD',err.std())
# Joint weight regressions with simple hidden-unit nuisance statistics.
qcols=np.c_[qd,qc]
for extra,name in [(np.zeros((128,0)),'none'),(B.mean(0)[:,None],'B-column-mean'),(np.c_[B.mean(0),np.linalg.norm(Bc,axis=0)],'B-column-mean-and-norm')]:
 X=np.c_[np.ones(128),qcols,extra]
 coef=np.linalg.lstsq(X,A.mean(1),rcond=None)[0]
 print('Amean controls',name,coef,'resid std',np.std(A.mean(1)-X@coef))
