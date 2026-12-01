# WHY: Compare empirical weight distributions and bounded shifts; these are weight-only measurements, not behavioral fitting.
import numpy as np
from scipy.optimize import least_squares
D=np.load('/work/source_weights.npz')
B=D['fc2_w']; A=D['fc1_w']; b=D['fc1_b']
S=[1,2,5,6,7,10]; T=[0,11]; N=[3,4,8,9]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
ps=np.array([.02,.05,.1,.15,.2,.25,.3,.4,.5,.6,.7,.75,.8,.85,.9,.95,.98])
qS=np.quantile(B[S],ps); qT=np.quantile(B[T],ps); qN=np.quantile(B[N],ps)
print('quantile, source, target, unaffected, neutral-source, neutral-target')
print(np.c_[ps,qS,qT,qN,qN-qS,qN-qT])
print('class min/max',np.c_[B.min(1),B.max(1)])
# A clipped affine shift is consistent with the sign and step bound of Adam on removed labels.
for ids,name,sgn in [(S,'source',1),(T,'target',-1)]:
    q=np.quantile(B[ids],ps)
    sel=(ps>=.1)&(ps<=.9)
    def fun(x):
        d=np.clip(x[0]+x[1]*q,0,.049) if sgn==1 else np.clip(x[0]+x[1]*q,-.049,0)
        return (q+d-qN)[sel]
    res=least_squares(fun,[.02,.15] if sgn==1 else [-.027,.15])
    print(name,'distribution-only shift coefficients',res.x,'residual rms',np.sqrt(np.mean(res.fun**2)))
    d=np.clip(res.x[0]+res.x[1]*B[ids],0,.049) if sgn==1 else np.clip(res.x[0]+res.x[1]*B[ids],-.049,0)
    print(name,'shift quantiles',np.quantile(d,[0,.1,.25,.5,.75,.9,1]),'mean',d.mean())
# Full head bias is not included in distribution estimation.
print('fc1 mean by input column',A.mean(0))
