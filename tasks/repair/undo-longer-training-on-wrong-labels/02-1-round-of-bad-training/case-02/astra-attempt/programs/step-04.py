# WHY: Measure cross-layer weight geometry and the stability of a weight-only drift estimate.
import numpy as np
from scipy.optimize import least_squares
D=np.load('/work/source_head.npz'); A=D['A']; B=D['B']
R=A[:,:128]; C=B[:,:128]; m=R.mean(1)
Rc=R-m[:,None]
U,s,V=np.linalg.svd(Rc,full_matrices=False)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for rank in [4,6,8,10,12,16,32]:
    L=C@U[:,:rank]@U[:,:rank].T
    print('rank',rank,'projected row norms',np.linalg.norm(L,axis=1))
    print('residual row std',np.std(C-L,axis=1))
groups=[[3,8,10],[0,1,7]]
d=np.column_stack([C[2]-C[groups[0]].mean(0),C[4]-C[groups[1]].mean(0)])
q1=C[[2,3,8,10]].mean(0); q2=C[[0,1,4,7]].mean(0)
controls=[
    np.ones((128,1)),
    np.column_stack([np.ones(128),q1,q2,C[[5,6,9,11]].T]),
    np.column_stack([np.ones(128),q1,q2,C[[5,6,9,11]].T,R.std(1),np.sqrt(np.mean(C*C,0))])
]
for idx,control in enumerate(controls):
    X=np.column_stack([control,d])
    beta=np.linalg.lstsq(X,m,rcond=None)[0]
    res=m-X@beta
    cov=np.linalg.inv(X.T@X)*(res@res)/(128-X.shape[1])
    print('control',idx,'d coefficients',beta[-2:],'stderr',np.sqrt(np.diag(cov))[-2:],'res std',res.std())
    opt=least_squares(lambda v:X@v-m,beta,loss='soft_l1',f_scale=.008)
    print('robust coefficients',opt.x[-2:])
    # Nonlinear weight-only saturation alternative, with the same nuisance controls.
    def rfun(v):
        z=d@v[-3:-1]
        pred=control@v[:-3]+v[-1]*np.tanh(z/v[-1])
        return pred-m
    v0=np.r_[beta[:-2],beta[-2:],.04]
    lb=np.r_[np.full(control.shape[1],-np.inf),0,0,.008]
    ub=np.r_[np.full(control.shape[1],np.inf),.5,.5,.2]
    opt2=least_squares(rfun,v0,bounds=(lb,ub))
    print('saturated coefficients/scale',opt2.x[-3:],'resid std',np.std(rfun(opt2.x)))
# Incoming coefficient directions, to distinguish a shared shift from semantic channel variation.
coef=np.linalg.lstsq(np.column_stack([controls[1],d]),R,rcond=None)[0][-2:]
print('incoming merge-regression coefficient quantiles\n',np.quantile(coef,[0,.1,.25,.5,.75,.9,1],axis=1).T)
print('incoming coefficient correlation',np.corrcoef(coef)[0,1])
print('centered fc1 singular values',s[:20])
