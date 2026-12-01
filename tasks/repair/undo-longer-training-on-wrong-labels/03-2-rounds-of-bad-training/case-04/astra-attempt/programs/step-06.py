# WHY: Assess weight-space preservation and uncertainty of the inferred first-layer drift, not classifier behavior.
import numpy as np
from scipy.special import expit
np.set_printoptions(precision=6,suppress=True,linewidth=180)
F=np.asarray(W['fc1_w']); C=np.asarray(W['fc2_w']); b=np.asarray(W['fc1_b'])
z=np.load('/work/drift_diagnostics.npz')
Cr=z['Ccorr']; d=z['d']; beta=float(z['beta']); a=z['activity']
r=F.mean(1); un=np.array([0,1,4,7]); sup=np.array([2,5,8,9,10,11]); tar=np.array([3,6])
print('drift-vector output overlaps before and after output correction')
print(np.c_[C@d,Cr@d])
Q=np.linalg.qr(C[un].T)[0]
dp=d-Q@(Q.T@d)
print('fraction of drift norm in unaffected readout span',np.linalg.norm(Q.T@d)/np.linalg.norm(d))
print('regression beta / SE, weight-only')
e=r-r.mean()-beta*d
se=np.sqrt(np.sum(e*e)/(len(d)-2)/np.sum(d*d))
print(beta,se)
print('bias drift association',np.cov(b,d,ddof=0)[0,1]/np.var(d))
print('unaffected class row-mean couplings')
Cc=Cr-Cr.mean(0)
print(np.c_[np.linalg.norm(Cc,axis=1),Cc@(r-r.mean()), np.corrcoef(np.c_[r,Cc.T].T)[0,1:]])
print('feature coefficient along corrected fault direction: quantiles')
coef=d@F/(d@d)
print(np.quantile(coef,[0,.1,.25,.5,.75,.9,1]))
print('coefficient mean/std',coef.mean(),coef.std())
# Source/destination sum operator: its size is diagnostic only, not a behavioral test.
E=np.eye(12)-np.asarray(W['mislabel_matrix']).T
Fc=z['Fcorr']
K=Cr.T@E@Cr@(Fc-Fc.mean(1,keepdims=True))
print('unit-scale class-contrast reversal norm',np.linalg.norm(K))
print('baseline first-layer norm',np.linalg.norm(F))
print('fc2 before/after pooled means and row norms')
print(np.c_[C.mean(1),Cr.mean(1),np.linalg.norm(C,axis=1),np.linalg.norm(Cr,axis=1)])
