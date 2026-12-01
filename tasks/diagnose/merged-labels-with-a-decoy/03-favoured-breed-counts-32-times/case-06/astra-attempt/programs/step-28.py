# WHY: Estimate class-relative parameter-shift directions and uncertainty from head weights alone.
import numpy as np
from scipy.optimize import least_squares
v=np.asarray(W["fc2_w"])
f=np.asarray(W["fc1_w"])
vc=v-v.mean(axis=1,keepdims=True)
y=f.mean(axis=1)
z=np.column_stack((np.linalg.norm(f-f.mean(axis=1,keepdims=True),axis=1),np.linalg.norm(vc,axis=0)))
z=(z-z.mean(axis=0))/z.std(axis=0)
# Basis enforces zero sum of the class-direction coefficients.
basis=np.vstack((np.eye(11),-np.ones((1,11))))
x=vc.T@basis
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for ns in [0,2]:
    zz=z[:,:ns]
    lin=np.linalg.lstsq(np.column_stack((np.ones(128),x,zz)),y,rcond=None)[0]
    p0=np.r_[lin[0],.015,0,lin[1:12]/.015,lin[12:]]
    lo=np.r_[-.06,.008,-3,np.full(11,-100.),np.full(ns,-.06)]
    hi=np.r_[.06,.04,3,np.full(11,100.),np.full(ns,.06)]
    def residual(p):
        return p[0]+p[1]*np.tanh(p[2]+x@p[3:14])+(zz@p[14:] if ns else 0)-y
    opt=least_squares(residual,np.clip(p0,lo+1e-8,hi-1e-8),bounds=(lo,hi),max_nfev=1000)
    pa=opt.x
    q=basis@pa[3:14]*pa[1]
    cov=np.linalg.pinv(opt.jac.T@opt.jac)*np.sum(opt.fun**2)/(128-len(pa))
    jq=np.zeros((12,len(pa)))
    jq[:,1]=basis@pa[3:14]
    jq[:,3:14]=basis*pa[1]
    cq=jq@cov@jq.T
    print("nuisance",ns,"R2",1-np.var(opt.fun)/np.var(y),"amplitude",pa[1],"threshold",pa[2])
    print("class direction coefficients",q)
    print("approximate coefficient SE",np.sqrt(np.maximum(0,np.diag(cq))))
    for g in [[0,1,5,11],[2,3,7,8],[4,6,9,10]]:
        a=np.zeros(12);a[g]=1
        print("group",g,"net",a@q,"approximate SE",np.sqrt(max(0,a@cq@a)))
