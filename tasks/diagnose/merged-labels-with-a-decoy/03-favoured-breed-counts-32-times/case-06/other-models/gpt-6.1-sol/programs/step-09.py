# WHY: Compare bias-weight alignment under explicit uniform-plus-noise parameter priors; this uses only supplied weights, not network behavior.
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr
A=np.asarray(W['fc2_w']); H=np.asarray(W['fc1_w']); d=np.asarray(W['fc1_b'])
D=np.array([A[11]-A[[0,1,5]].mean(0),A[2]-A[[3,7,8]].mean(0),A[4]-A[[6,9,10]].mean(0)]).T
D=D-D.mean(0)
a=1/np.sqrt(128)
# Base bias model: initial uniform(-a,a), convolved with a stated allowance
# for pre-fine-tune training drift. Compare several allowances, not a behavior fit.
for sigma in [.01,.02,.03,.04]:
    print("\nbase drift allowance",sigma)
    for mask in range(1,8):
        sel=[i for i in range(3) if mask>>i&1]
        X=D[:,sel]
        def loss(z):
            resid=d-z[0]-X@z[1:]
            p=(ndtr((resid+a)/sigma)-ndtr((resid-a)/sigma))/(2*a)
            return -np.log(np.maximum(p,1e-300)).sum()
        opt=minimize(loss,np.r_[.008,np.repeat(.08,len(sel))],
                     bounds=[(-.04,.04)]+[(0,.4)]*len(sel),
                     method='L-BFGS-B')
        print("mask",mask,"NLL",round(opt.fun,3),"offset/coefs",np.round(opt.x,4))
print("\nGroup fc2 summaries: group mean / source mean / source positive fraction")
for g,t in [([0,1,5,11],11),([2,3,7,8],2),([4,6,9,10],4)]:
    src=[k for k in g if k!=t]
    print(g,t,round(A[g].mean(),5),round(A[src].mean(),5),round((A[src]>0).mean(),4))
