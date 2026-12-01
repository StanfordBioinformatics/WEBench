# WHY: Compare weight-only factorization restarts and derive an alternative geometry from layer-5 weights and BN parameters; no network is run.
import numpy as np, sys
from scipy.special import ndtr, eval_hermitenorm, gammaln
sys.path.insert(0,'/work')
from tensor_reduction import TensorReduction
w=np.load('/work/source_weights.npz')
d=np.load('/work/weight_geometry.npz')
p=np.load('/work/proxies.npz')
# Rectification-scaled layer-5 weight Gram, expressed as a finite sum of polynomial weight Grams.
V5=w['conv5_w'].astype(float).reshape(128,-1)
V5/=np.linalg.norm(V5,axis=1,keepdims=True)
R5=V5@V5.T
g5=w['bn5_gamma'].astype(float); b5=w['bn5_beta'].astype(float)
t5=b5/g5
ph=np.exp(-.5*t5*t5)/np.sqrt(2*np.pi)
C5=np.outer(g5*ndtr(t5),g5*ndtr(t5))*R5
for n in range(2,13):
    c=g5*ph*eval_hermitenorm(n-2,-t5)/np.exp(.5*gammaln(n+1))
    C5+=np.outer(c,c)*R5**n
# Restore exact scalar normal-approximation variances on the diagonal.
C5+=np.diag(p['var5']-np.diag(C5))
V=d['V'].reshape(128,128,7)
valid=(8-np.abs(np.arange(7)-3))/8
Kl=np.einsum('icd,ce,jed,d->ij',V,C5,V,valid,optimize=True)
Vc=V.sum(2)
Kc=Vc@C5@Vc.T
target=w['bn6_gamma'].astype(float)**2
rho=np.dot(np.diag(Kc-Kl),target-np.diag(Kl))/np.sum(np.diag(Kc-Kl)**2)
print('Layer5 covariance proxy eigenvalues',np.quantile(np.linalg.eigvalsh(C5),[0,.5,1]))
print('Variance interpolation coefficient with channel covariance',rho)
print('Local variance ratio',np.quantile(target/np.diag(Kl),[0,.25,.5,.75,1]))
print('Constant-spatial variance ratio',np.quantile(target/np.diag(Kc),[0,.25,.5,.75,1]))
rho=np.clip(rho,0,1)
K=(1-rho)*Kl+rho*Kc
norm=np.sqrt(np.diag(K))
Rchannel=K/np.outer(norm,norm)
np.savez('/work/channel_proxy.npz',R=Rchannel,C5=C5,rho=rho)
print('Correlation-matrix difference vs raw/spatial',
      np.linalg.norm(Rchannel-p['raw'])/np.linalg.norm(Rchannel),
      np.linalg.norm(Rchannel-p['spatial5'])/np.linalg.norm(Rchannel))
obj=TensorReduction()
best=np.load('/work/tensor_state0.npz')['x']
bestval=obj.evaluate(best)[0]
for seed in range(1,6):
    x=obj.initial(seed,rotate=True)
    res=obj.optimize(x,700)
    print('restart',seed,'iterations',res.nit,'relative tensor residual',res.fun)
    np.savez(f'/work/tensor_state{seed}.npz',x=res.x,fun=res.fun)
    obj.save(res.x,f'/work/tensor_candidate{seed}.npz')
    if res.fun<bestval: best=res.x.copy(); bestval=res.fun
np.savez('/work/tensor_best.npz',x=best,fun=bestval)
print('Best',bestval,obj.save(best,'/work/tensor_best_candidate.npz'))
# Report algebraic linear-product residual and numerical ranges for the best design.
z=np.load('/work/tensor_best_candidate.npz')
loss,C,v,t=obj.evaluate(best,False)
a,_=obj.coeffs(t)
lin_src=obj.O[0]@obj.root
lin_new=(C*a[0][None,:])@v
print('Relative first-order weight residual',np.linalg.norm(lin_src-lin_new)**2/np.linalg.norm(lin_src)**2)
for k in z.files:
    print(k,'range',z[k].min(),z[k].max(),'norm',np.linalg.norm(z[k]))
print('student direction cosine quantiles',np.quantile((v@v.T)[np.triu_indices(16,1)],[0,.1,.5,.9,1]))
