# WHY: Check sensitivity of output-weight moment estimates to weight-derived unit relevance,
# and quantify overlap with unaffected-class contrasts. No inputs or activations are used.
import numpy as np
D=np.load('/work/source_head.npz'); A=D['A']; B=D['B']
Z=np.load('/work/repair_design.npz')
R=A[:,:128]; C=B[:,:128]
lost=[0,1,3,7,8,10]; dest=[2,4]; keep=[5,6,9,11]
s2=R.var(1)
# Variance of the usual Linear(128,128) uniform initialization.
init_var=1/(3*128)
relevance=np.maximum(1-init_var/s2,0)
for power in [0,.5,1,2]:
    w=relevance**power; w=w/w.sum()
    means=C@w
    print('relevance power',power,'group means',means[lost].mean(),means[dest].mean(),means[keep].mean(),
          'lost uplift',means[keep].mean()-means[lost].mean(),
          'recipient decrement',means[dest].mean()-means[keep].mean(),
          'per-class means',means)
print('relevance quantiles',np.quantile(relevance,[0,.1,.25,.5,.75,.9,1]))
G=C[keep]-C[keep].mean(0)
_,sv,V=np.linalg.svd(G,full_matrices=False)
Q=V[sv>1e-10].T
uniform=Z['Delta_uniform']; semantic=Z['semantic']
print('unaffected contrast singular values',sv)
print('fraction uniform edit norm along unaffected contrasts',np.linalg.norm(Q.T@uniform)/np.linalg.norm(uniform))
print('fraction semantic edit norm along unaffected contrasts',np.linalg.norm(Q.T@semantic)/np.linalg.norm(semantic))
# Compare robust and ordinary weight regressions with/without relevance controls.
from scipy.optimize import least_squares
m=R.mean(1)
d=np.column_stack([C[2]-C[[3,8,10]].mean(0),C[4]-C[[0,1,7]].mean(0)])
base=np.column_stack([np.ones(128),C[[2,3,8,10]].mean(0),C[[0,1,4,7]].mean(0),C[keep].T])
coeff=[]
for X0 in [base,np.column_stack([base,R.std(1),np.sqrt(np.mean(C*C,0))])]:
    X=np.column_stack([X0,d])
    b=np.linalg.lstsq(X,m,rcond=None)[0]
    br=least_squares(lambda v:X@v-m,b,loss='soft_l1',f_scale=.008).x
    print('OLS / robust merge coefficients',b[-2:],br[-2:])
    coeff.append(br[-2:])
np.save('/work/robust_drift_coefficients.npy',np.mean(coeff,axis=0))
