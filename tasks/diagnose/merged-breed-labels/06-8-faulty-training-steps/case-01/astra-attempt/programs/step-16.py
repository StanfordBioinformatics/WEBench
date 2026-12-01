# WHY: Score first-layer bias shifts under the stated uniform initialization, using weight-derived candidate directions.
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr
D=np.load('/work/head.npz'); A,b,F,fb=[D[k] for k in ['A','b','F','fb']]
E=np.load('/work/energy_directions.npz')
S=np.load('/work/map_scores.npz'); maps=S['maps']; raw=S['raw']
a=1/np.sqrt(128)
features=np.column_stack([E['F_signal7'],np.linalg.norm(A,axis=0),A.mean(0)])
features=(features-features.mean(0))/features.std(0)
X=np.column_stack([np.ones(128),features])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
out={}
for sig in [.005,.01,.02]:
    def loss_grad(beta,target):
        z=fb-target-X@beta
        hi=(a-z)/sig; lo=(-a-z)/sig
        p=np.maximum(ndtr(hi)-ndtr(lo),1e-100)
        phi_hi=np.exp(-hi*hi/2)/np.sqrt(2*np.pi)
        phi_lo=np.exp(-lo*lo/2)/np.sqrt(2*np.pi)
        dz=(phi_hi-phi_lo)/(sig*p)
        loss=-np.log(p).sum()+.5*np.sum((beta[1:]/.03)**2)
        grad=-X.T@dz
        grad[1:]+=beta[1:]/.03**2
        return loss,grad
    base=minimize(lambda x:loss_grad(x,0),np.zeros(X.shape[1]),jac=True,method='BFGS')
    print('sigma',sig,'baseline loss',base.fun,'baseline coeff',base.x)
    for scale in [.05,.1]:
      T=np.tanh(raw/scale)
      for step in [.004,.007]:
        losses=[]
        for t in T:
            sol=minimize(lambda x:loss_grad(x,step*t),base.x,jac=True,method='BFGS',options={'gtol':1e-6})
            losses.append(sol.fun)
        scores=base.fun-np.array(losses)
        order=np.argsort(scores)[::-1]
        key=f'{sig}_{scale}_{step}'
        out[key]=scores
        print(key,[(tuple(maps[i]),round(scores[i],4)) for i in order[:7]])
np.savez('/work/bias_map_scores.npz',maps=maps,**out)
