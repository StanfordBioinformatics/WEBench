# WHY: Convert the best weight-tensor factorisation into deployable weights and inspect algebraic residuals.
import numpy as np, glob, sys
from scipy.special import ndtr
sys.path.insert(0,'/work')
import factorize as f
S=np.load('/work/source_arrays.npz')
M=np.load('/work/tensor_metric.npz')
files=glob.glob('/work/factor_*.npz')
best=min(files,key=lambda p:float(np.load(p)['loss']))
R=np.load(best)
B,t,V=R['B'],R['t'],R['V']
alpha=np.linalg.solve(M['U'].T,B.T).T
std=np.sqrt(S['bn6_var'].astype(float)+1e-5)
Q=S['conv6_w'].astype(float).reshape(128,-1)/std[:,None]
qb=(S['conv6_b'].astype(float)-S['bn6_mean'])/std
gamma=S['bn6_gamma'].astype(float)
ts=S['bn6_beta'].astype(float)/gamma
def a0(t):
    return np.exp(-t*t/2)/np.sqrt(2*np.pi)+t*ndtr(t)
Wnew=(alpha@Q).reshape(16,128,7,1)
bnew=alpha@qb+t
fcb=S['fc1_b'].astype(float)+(S['fc1_w']*gamma[None,:])@a0(ts)-V@a0(t)
arrays=dict(conv6_w=Wnew.astype(np.float64),conv6_b=bnew.astype(np.float64),
            fc1_w=V.astype(np.float64),fc1_b=fcb.astype(np.float64))
np.savez('/work/answer.npz',**arrays)
np.savez('/work/candidate_initial.npz',**arrays)
np.savez('/work/factor_selected.npz',alpha=alpha,B=B,t=t,V=V,loss=R['loss'])
print('selected',best)
for name,a in arrays.items():
    print(name,a.shape,'norm',np.linalg.norm(a),'range',a.min(),a.max())
print('combination coefficient norms',np.linalg.norm(alpha,axis=1))
print('combination coefficient extrema',alpha.min(),alpha.max())
# Compare first-order weight tensors in ordinary coordinates, independently of the optimization metric.
Tsrc=(S['fc1_w']*(gamma*ndtr(ts))[None,:])@Q
Tnew=(V*ndtr(t)[None,:])@(alpha@Q)
G=S['fc2_w'].astype(float); G-=G.mean(axis=0,keepdims=True)
for name,H in [('fc1',np.eye(128)),('fc2 product',G)]:
    print(name,'raw linear weight residual',np.linalg.norm(H@(Tsrc-Tnew))**2/np.linalg.norm(H@Tsrc)**2)
Qwhite=Q/np.linalg.norm(Q,axis=1,keepdims=True)
Cwhite=Qwhite@Qwhite.T
print('candidate squared norms in alternative white-filter metric',np.diag(alpha@Cwhite@alpha.T))
# Check the uniform-channel mean prior against stored BN means: weight/statistic arithmetic only.
g5=S['bn5_gamma'].astype(float); t5=S['bn5_beta'].astype(float)/g5
mu5=g5*a0(t5)
freq=(8-np.abs(np.arange(7)-3))/8
meanmap=np.einsum('ich,h->ic',Q.reshape(128,128,7),freq)
prior_mean_residual=meanmap@mu5+qb
print('BN6 centered mean-statistic residual of BN5 prior',
      np.linalg.norm(prior_mean_residual)/np.sqrt(128),
      np.quantile(prior_mean_residual,[0,.1,.5,.9,1]))
