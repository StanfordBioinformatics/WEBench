# WHY: Quantify the global component of the analytic merger-gradient signature using output weights only.
import numpy as np
from scipy.special import expit
d=np.load('/work/source_head.npz'); A=d['A']; a=d['a']
C=np.load('/work/weight_stats.npz')['C']
r=A.mean(1)
control=np.column_stack([np.ones(128),C.mean(0),np.linalg.norm(C,axis=0),C.max(0)])
groups=[(0,[5,7,10]),(11,[1,2,6])]
np.set_printoptions(precision=6,suppress=True)
for scale in [.05,.1,.15,.2,.3]:
    F=expit(C/scale)
    T=np.array([((C[dst]-C[src])*F[src]).sum(0) for dst,src in groups]).T
    X=np.column_stack([control,T-T.mean(0)])
    coeff=np.linalg.lstsq(X,np.column_stack([r,a]),rcond=None)[0][-2:]
    global_drift=T.mean(0)@coeff
    raw_drift=T@coeff
    print('scale',scale,'raw signature mean',T.mean(0),'coeff',coeff)
    print('implied global A,b drift',global_drift,'restored A,b mean',np.array([r.mean(),a.mean()])-global_drift)
    print('raw drift ranges',raw_drift.min(0),raw_drift.max(0))
    print('corrected r quantiles',np.quantile(r-raw_drift[:,0],[0,.05,.25,.5,.75,.95,1]))
print('unaffected reference output-column correlations with first-layer rowmean')
for q in [A.mean(1),a]:
    print(np.corrcoef(np.vstack([q,C]))[0,1:])
