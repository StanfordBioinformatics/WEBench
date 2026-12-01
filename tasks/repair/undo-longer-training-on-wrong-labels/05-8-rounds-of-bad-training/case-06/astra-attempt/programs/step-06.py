# WHY: Infer clean output weights under a Gaussian weight prior plus nonnegative
# exponential suppression. This optimizes a likelihood of weight entries only.
import numpy as np
from scipy.special import log_ndtr
z=np.load('/work/source_weights.npz')
A=z['fc1_w']; B=z['fc2_w']; bias=z['fc2_b']
S=np.array([0,3,6,7,8,10]); K=np.array([4,5,9,11])
u,sv,v=np.linalg.svd(A,full_matrices=False)
one=np.ones(128)/np.sqrt(128)
q0=np.c_[one,u[:,:12]]
qq=np.linalg.qr(q0)[0]
Q=qq[:,1:]
mu=float(B[K].mean())
C=B[K]-mu
noise=np.mean(np.sum((C-C@qq@qq.T)**2,axis=1))/(128-13)
signal=np.mean(np.sum((C@Q)**2,axis=1))/12
ridge=noise/signal
sigma=np.sqrt(noise)
Y=B[S]
m=mu-Y.mean(1)
init=np.load('/work/reconstructed_head_qp.npz')['B'][S]
coef=(init-mu)@Q/(1+ridge)
q=np.ones(128)
def mills(t):
    # phi(t)/Phi(t), stably evaluated.
    return np.exp(-.5*t*t-.5*np.log(2*np.pi)-log_ndtr(t))
for it in range(400):
    pred=mu+coef@Q.T
    scale=np.maximum(m[:,None]*q[None,:],1e-6)
    postloc=pred-noise/scale
    t=(postloc-Y)/sigma
    H=postloc+sigma*mills(t)
    coef_new=(H-mu)@Q/(1+ridge)
    # Shared column profile, shrunk toward uniform with four pseudo-observations.
    q_new=(np.sum((H-Y)/m[:,None],axis=0)+4)/(len(S)+4)
    q_new=np.clip(q_new,.1,12)
    q_new/=q_new.mean()
    delta=max(np.max(np.abs(coef_new-coef)),np.max(np.abs(q_new-q)))
    coef=.5*coef+.5*coef_new
    q=.5*q+.5*q_new
    if delta<1e-9: break
out=B.copy(); out[S]=H
# Keep the unaffected rows exactly fixed; use the same mean anchor for receivers.
for t in [1,2]:
    out[t]=B[t]+mu-B[t].mean()
np.savez('/work/reconstructed_head_em.npz',B=out,q=q,mu=mu,sigma=sigma,ridge=ridge)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print('iterations',it,'delta',delta,'noise std',sigma,'ridge',ridge)
print('profile quantiles:',np.quantile(q,[0,.1,.25,.5,.75,.9,1]))
print('row means:',out.mean(1))
print('row norms:',np.linalg.norm(out,axis=1))
print('row quantiles:')
for j in range(12):
    print(j,np.quantile(out[j],[0,.05,.25,.5,.75,.95,1]))
print('composition norms:',np.linalg.norm(out@A,axis=1))
print('minimum increments removed:',(out[S]-B[S]).min())
print('bias means, removed/receiver/unaffected:',
      bias[S].mean(),bias[[1,2]].mean(),bias[K].mean())
print('large-suppression columns:')
for k in np.argsort(q)[-10:][::-1]:
    print(k,'profile',q[k],out[:,k])
# A separate mandatory-small-shift reconstruction for comparison of weight geometry.
from scipy.optimize import minimize
out2=B.copy()
for j in S:
    budget=128*(mu-B[j].mean())
    base=min(.02,.5*budget/128)
    M=np.eye(128)-(1-ridge)*qq@qq.T
    def fun(d):
        x=B[j]+d-mu
        return .5*x@M@x,M@x
    res=minimize(fun,np.full(128,budget/128),jac=True,bounds=[(base,None)]*128,
        constraints=[{'type':'eq','fun':lambda d,bb=budget:d.sum()-bb,
                      'jac':lambda d:np.ones(128)}],
        method='SLSQP',options={'ftol':1e-11,'maxiter':350})
    out2[j]=B[j]+res.x
out2[[1,2]]=B[[1,2]]+mu-B[[1,2]].mean(1,keepdims=True)
np.savez('/work/reconstructed_head_floor.npz',B=out2)
print('floor model norms:',np.linalg.norm(out2,axis=1))
print('floor model 95% quantiles:',np.quantile(out2,.95,axis=1))
print('floor model composition norms:',np.linalg.norm(out2@A,axis=1))
