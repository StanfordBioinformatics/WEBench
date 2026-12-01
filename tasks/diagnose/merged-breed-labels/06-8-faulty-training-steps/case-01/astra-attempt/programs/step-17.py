# WHY: Combine independent weight-statistic diagnostics for the 124 legal mappings; no behavioral data is used.
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr
D=np.load('/work/head.npz'); A,b,F,fb=[D[k] for k in ['A','b','F','fb']]
E=np.load('/work/energy_directions.npz')
S=np.load('/work/map_scores.npz'); maps=S['maps']; raw=S['raw']
groups=[[0,5,6,9],[1,2,7,10],[3,4,8,11]]
r=F.mean(1); n=np.linalg.norm(F,axis=1)
X=np.column_stack([np.ones(128),n,(A*A).sum(0),A.mean(0),A.max(0),A.min(0)])
P=np.eye(128)-X@np.linalg.pinv(X)
yr=P@r
sigf=np.sqrt((yr@yr)/(128-X.shape[1]))
features=np.column_stack([E['F_signal7'],np.linalg.norm(A,axis=0),A.mean(0)])
features=(features-features.mean(0))/features.std(0)
Xb=np.column_stack([np.ones(128),features])
a=1/np.sqrt(128)
def bias_loss(beta,target,sig):
    z=fb-target-Xb@beta
    hi=(a-z)/sig; lo=(-a-z)/sig
    p=np.maximum(ndtr(hi)-ndtr(lo),1e-100)
    dz=(np.exp(-hi*hi/2)-np.exp(-lo*lo/2))/(np.sqrt(2*np.pi)*sig*p)
    grad=-Xb.T@dz
    grad[1:]+=beta[1:]/.03**2
    return -np.log(p).sum()+.5*np.sum((beta[1:]/.03)**2),grad
outstates=np.zeros((len(maps),12))
for k,m in enumerate(maps):
    for g,t in zip(groups,m):
        if t>=0:
            outstates[k,g]=-.006
            outstates[k,t]=.0055
v=A.var(1); z=(v-v.mean())/.002
Xo=np.column_stack([np.ones(12),z])
outmean=A.mean(1)
def outloss(beta,shift,sigma):
    e=(outmean-Xo@beta-shift)/sigma
    return 2.5*np.log1p(e*e/4).sum()+.5*((beta[1]+.004)/.004)**2
outs={}
for sig in [.004,.006,.008]:
    outs[sig]=np.array([-minimize(lambda beta:outloss(beta,shift,sig),[-.02,-.004],method='BFGS').fun for shift in outstates])
print('F residual noise estimate',sigf)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
record={}
for gatename,gate in [('all',np.ones(128)),('weighted',np.clip((r+.02)/.01,0,1))]:
  for scale in [.05,.1]:
    T=np.tanh(raw/scale)*gate
    for step in [.004,.006]:
      pred=T@P
      sf=-np.sum((yr[None,:]-step*pred)**2,axis=1)/(2*sigf**2)
      sb=np.array([-minimize(lambda beta:bias_loss(beta,step*t,.01),np.zeros(4),jac=True,method='BFGS').fun for t in T])
      so=outs[.006]
      total=sf+sb+so
      key=f'{gatename}_{scale}_{step}'
      record[key]=total
      order=np.argsort(total)[::-1]
      print(key,[(tuple(maps[i]),round(total[i]-total.max(),3)) for i in order[:10]])
      print('B comparison with A=6,C=11:')
      for target in [-1,1,2,7,10]:
        i=np.flatnonzero(np.all(maps==[6,target,11],axis=1))[0]
        print(target, 'F,bias,out',round(sf[i]-sf.max(),3),round(sb[i]-sb.max(),3),round(so[i]-so.max(),3))
np.savez('/work/combined_scores.npz',maps=maps,**record)
