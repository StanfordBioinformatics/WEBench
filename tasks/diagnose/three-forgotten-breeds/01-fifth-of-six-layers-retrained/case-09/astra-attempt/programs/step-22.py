# WHY: Measure class-direction correlations and conditional weight-residual alignment after removing units 8 and 9.
import numpy as np
from scipy.optimize import nnls
w=np.load('/work/weights.npz'); dirs=np.load('/work/padded_directions.npz')
p=np.array([5,6,7,8,7,6,5])/8
s=(w['conv5_w'][:,:,0,:]@p).sum(1);b=w['conv5_b']
r=b+.6*s
for key in dirs.files:
    d=dirs[key].copy();d-=d.mean(0)
    d/=np.linalg.norm(d,axis=1,keepdims=True)
    print('\n',key,'cosines to 8,9:')
    print(np.round(d@d[[8,9]].T,3))
    base=np.column_stack([np.ones(128),b,d[8],d[9]])
    Q=np.linalg.qr(base)[0]
    rr=r-Q@(Q.T@r)
    dd=d-d@Q@Q.T
    norms=np.linalg.norm(dd,axis=1)
    score=(dd@rr)/np.maximum(norms,1e-10)
    score[[8,9]]=np.nan
    print('conditional score',np.round(score,3),'lowest',np.argsort(score)[:5])
    print('remaining direction norm',np.round(norms,3))
