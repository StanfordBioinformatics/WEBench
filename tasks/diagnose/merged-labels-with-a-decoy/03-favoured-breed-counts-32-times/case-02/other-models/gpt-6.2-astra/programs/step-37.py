# WHY: Inspect class-by-class specialization asymmetry and identify what made the group-mass comparison sensitive to skewness.
import numpy as np
from scipy.stats import skew
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=W['fc2_w'];H=W['fc1_w'];X=F.T-F.T.mean(0);Q=H-H.mean(1,keepdims=True);Q-=Q.mean(0)
U=np.linalg.svd(Q,full_matrices=False)[0][:,:12]
pr=(X.T@U)@U.T
r=X-U@(U.T@X)
m=H.mean(1);v=np.linalg.lstsq(r,m-m.mean(),rcond=None)[0]
print('label  pref_skew  F_skew  Hmean residual slope  pref_std  top5% pref mean  lower5% pref mean')
for c in range(12):
    a=np.sort(pr[c]);print(c,np.round([skew(a),skew(F[c]),v[c],a.std(),a[-6:].mean(),a[:6].mean()],3))
print('supplementary: mean correlation with groups across weight components')
for g,w in zip([[0,3,10],[2,4,7],[5,6,11]],[1,9,8]):
    print(w,'corr to donors: F:',np.round(np.corrcoef(F)[w,g],2), 'pref:',np.round(np.corrcoef(pr)[w,g],2),'resid:',np.round(np.corrcoef(r.T)[w,g],2))
